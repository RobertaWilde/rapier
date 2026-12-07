//! Budgeted fracture fragments.
//!
//! A shattering wall can produce thousands of pieces in a single contact. Spawning a rigid body
//! and collider for every candidate is both expensive and unbounded. [`FragmentSet`] puts a
//! deterministic budget and merge policy in front of that allocation:
//!
//! - an impact below [`FragmentConfig::min_impulse`] never fragments;
//! - a candidate above [`FragmentConfig::max_fragment_volume`] never fragments;
//! - active fragments are capped by [`FragmentConfig::max_fragments`];
//! - a single impact is capped by [`FragmentConfig::max_fragments_per_impact`];
//! - small fragments are coalesced before spawning, then merged if they still exceed
//!   [`FragmentConfig::max_small_fragments`].
//!
//! Every fragment has a row in [`FragmentTable`] carrying its body/collider handles, current
//! aggregated volume, spawn time, and merge target. Budget checks happen in
//! [`FragmentSet::plan_impact`] and/or [`FragmentSet::request_fragment`] *before* any body is
//! inserted.
//!
//! Sleeping fragments deliberately keep their budget slot. A sleeping body is not free: it still
//! owns a body, collider, broad-phase proxy, snapshot entry, and merge-table row. Budget
//! reclamation is explicit through [`FragmentSet::remove_fragment`] or merger removal.
//!
//! Fragments use their own collision layer by default. This prevents any pair of fragments from
//! entering the narrow phase, which is what keeps large overlapping explosions bounded. Fragments
//! still collide with ordinary colliders (whose default filter includes all groups). Set
//! [`FragmentConfig::isolate_fragments`] to `false` or provide custom
//! [`FragmentConfig::fragment_groups`] to opt out.

use crate::alloc_prelude::*;
use crate::data::arena::{Arena, Index};
use crate::dynamics::{RigidBodyBuilder, RigidBodyHandle};
use crate::geometry::{
    ColliderBuilder, ColliderHandle, Group, InteractionGroups, InteractionTestMode,
};
use crate::math::{Real, Vector};

/// The unique handle of a fragment row in a [`FragmentTable`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[repr(transparent)]
pub struct FragmentHandle(pub(crate) Index);

impl FragmentHandle {
    /// Converts this handle into its `(index, generation)` components.
    pub fn into_raw_parts(self) -> (u32, u32) {
        self.0.into_raw_parts()
    }

    /// Reconstructs a handle from its `(index, generation)` components.
    pub fn from_raw_parts(index: u32, generation: u32) -> Self {
        Self(Index::from_raw_parts(index, generation))
    }

    /// An always-invalid fragment handle.
    pub fn invalid() -> Self {
        Self(Index::from_raw_parts(
            crate::INVALID_U32,
            crate::INVALID_U32,
        ))
    }

    /// Whether this is the sentinel returned by [`Self::invalid`].
    pub fn is_invalid(self) -> bool {
        self == Self::invalid()
    }
}

/// The policy governing fragment generation, merging, and the active-fragment budget.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentConfig {
    /// Hard cap on active fragment rows. This is the quantity budget.
    pub max_fragments: usize,
    /// Hard cap on candidate fragments accepted by one impact.
    pub max_fragments_per_impact: usize,
    /// Minimum contact impulse magnitude that can create fragments.
    pub min_impulse: Real,
    /// Candidates with a volume above this stay whole (they are not shattered).
    pub max_fragment_volume: Real,
    /// Fragments at or below this volume are considered small.
    pub small_fragment_volume: Real,
    /// Maximum number of active small fragments. Excess small pieces are merged before
    /// generation when possible and immediately after insertion otherwise.
    pub max_small_fragments: usize,
    /// How many large-fragment candidates are inspected for an overlapping merge target.
    pub merge_search_limit: usize,
    /// How long an inactive merged row remains queryable in the table for diagnostics.
    pub merged_record_lifetime: Real,
    /// Isolate fragments from each other while keeping them collidable with the rest of the
    /// scene. This is essential for dense explosions with thousands of initially overlapping
    /// pieces.
    pub isolate_fragments: bool,
    /// Collision groups assigned to fragments that still have the default all/all groups.
    pub fragment_groups: InteractionGroups,
}

impl Default for FragmentConfig {
    fn default() -> Self {
        Self {
            max_fragments: 10_000,
            max_fragments_per_impact: 5_000,
            min_impulse: 0.5,
            max_fragment_volume: 4.0,
            small_fragment_volume: 0.01,
            max_small_fragments: 64,
            merge_search_limit: 16,
            merged_record_lifetime: 2.0,
            isolate_fragments: true,
            fragment_groups: default_fragment_groups(),
        }
    }
}

impl FragmentConfig {
    /// Returns a configuration with internally consistent limits.
    ///
    /// Invalid volumes are replaced by safe defaults. `max_fragments_per_impact` is clamped to
    /// `max_fragments`, and at least one small-fragment slot is kept (unless the whole budget is
    /// zero) so a small-only impact always has a legal merge target.
    pub fn sanitized(mut self) -> Self {
        let defaults = Self::default();
        if !self.max_fragment_volume.is_finite() || self.max_fragment_volume <= 0.0 {
            self.max_fragment_volume = defaults.max_fragment_volume;
        }
        if !self.small_fragment_volume.is_finite()
            || self.small_fragment_volume <= 0.0
            || self.small_fragment_volume > self.max_fragment_volume
        {
            self.small_fragment_volume =
                defaults.small_fragment_volume.min(self.max_fragment_volume);
        }
        if !self.min_impulse.is_finite() || self.min_impulse < 0.0 {
            self.min_impulse = defaults.min_impulse;
        }
        if !self.merged_record_lifetime.is_finite() || self.merged_record_lifetime < 0.0 {
            self.merged_record_lifetime = defaults.merged_record_lifetime;
        }
        self.max_fragments_per_impact = self.max_fragments_per_impact.min(self.max_fragments);
        self.max_small_fragments = if self.max_fragments == 0 {
            0
        } else {
            self.max_small_fragments.min(self.max_fragments).max(1)
        };
        self.merge_search_limit = self.merge_search_limit.max(1);
        self
    }
}

fn default_fragment_groups() -> InteractionGroups {
    InteractionGroups::new(
        Group::GROUP_16,
        Group::ALL.difference(Group::GROUP_16),
        InteractionTestMode::And,
    )
}

/// One piece produced by a shatter.
///
/// The supplied body and collider builders are moved to `center` and attached when the
/// fragment's budget reservation succeeds. The collider builder is untouched when it has non-default
/// collision groups, so callers can override fragment collision filtering.
#[derive(Clone, Debug)]
pub struct FragmentCandidate {
    /// Volume of the piece, used for generation and merging decisions.
    pub volume: Real,
    /// World-space center of the piece.
    pub center: Vector,
    /// Bounding radius used for overlap-aware merging.
    pub radius: Real,
    /// Rigid-body template. Its translation is replaced by `center`.
    pub body: RigidBodyBuilder,
    /// Collider template attached to the spawned body.
    pub collider: ColliderBuilder,
}

impl FragmentCandidate {
    /// Creates a spherical fragment candidate around `center`.
    pub fn new(volume: Real, center: Vector, radius: Real) -> Self {
        Self {
            volume,
            center,
            radius,
            body: RigidBodyBuilder::dynamic().translation(center),
            collider: ColliderBuilder::ball(radius),
        }
    }

    /// Replaces the rigid-body template.
    pub fn with_body(mut self, body: RigidBodyBuilder) -> Self {
        self.body = body;
        self
    }

    /// Replaces the collider template.
    pub fn with_collider(mut self, collider: ColliderBuilder) -> Self {
        self.collider = collider;
        self
    }
}

/// A contact impact and all candidate pieces it could produce.
#[derive(Clone, Debug)]
pub struct FragmentImpact {
    /// Contact impulse magnitude.
    pub impulse: Real,
    /// World-space impact origin. Useful for impact-scaled effects and diagnostic merging.
    pub origin: Vector,
    /// Simulation time at which the impact happened.
    pub spawned_at: Real,
    /// Candidate pieces, in deterministic acceptance order.
    pub fragments: Vec<FragmentCandidate>,
}

impl FragmentImpact {
    /// Creates an impact with no candidate yet.
    pub fn new(impulse: Real, origin: Vector, spawned_at: Real) -> Self {
        Self {
            impulse,
            origin,
            spawned_at,
            fragments: Vec::new(),
        }
    }

    /// Creates an impact from an impulse vector, using its magnitude for thresholding.
    pub fn from_impulse_vector(impulse: Vector, origin: Vector, spawned_at: Real) -> Self {
        Self::new(impulse.length(), origin, spawned_at)
    }

    /// Appends one candidate.
    pub fn push(&mut self, fragment: FragmentCandidate) {
        self.fragments.push(fragment);
    }

    /// Appends candidates and returns `self` for builder-style construction.
    pub fn with_fragments(
        mut self,
        fragments: impl IntoIterator<Item = FragmentCandidate>,
    ) -> Self {
        self.fragments.extend(fragments);
        self
    }
}

/// Why a candidate fragment was not generated.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub enum FragmentRejectReason {
    /// The impact did not exceed [`FragmentConfig::min_impulse`].
    ImpulseBelowThreshold,
    /// The volume or radius was non-positive/non-finite.
    InvalidSize,
    /// The piece is too large to shatter under [`FragmentConfig::max_fragment_volume`].
    VolumeAboveMaximum,
    /// The active quantity budget or per-impact cap would be exceeded.
    BudgetExhausted,
}

/// Result of one imperative fragment request.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub enum FragmentDecision {
    /// A new active fragment row was inserted.
    Spawned(FragmentHandle),
    /// The requested piece was inserted but immediately merged into an existing target.
    Merged {
        /// The inactive source row.
        source: FragmentHandle,
        /// The active row that absorbed its volume.
        target: FragmentHandle,
    },
    /// No row was inserted.
    Rejected(FragmentRejectReason),
}

/// One fragment row in the generation table.
///
/// Inactive rows are retained briefly (`merged_record_lifetime`) so callers can inspect where
/// their volume and body went. They never count against [`FragmentConfig::max_fragments`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentRecord {
    /// The spawned rigid body, if this row generated one.
    pub body: Option<RigidBodyHandle>,
    /// The spawned collider, if this row generated one.
    pub collider: Option<ColliderHandle>,
    /// Current volume, including volume absorbed from merged fragments.
    pub volume: Real,
    /// Simulation time at which this row was generated.
    pub spawn_time: Real,
    /// The fragment that absorbed this row's volume, if it was merged.
    pub merge_target: Option<FragmentHandle>,
    /// World-space center at generation time.
    pub center: Vector,
    /// Bounding radius at generation time.
    pub radius: Real,
    /// Whether this row currently occupies one unit of the fragment budget.
    pub active: bool,
}

/// The fragment-volume-spawn-time-merge-target table.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentTable {
    records: Arena<FragmentRecord>,
}

impl FragmentTable {
    /// Creates an empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of rows, active and diagnostic tombstones included.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Number of currently active fragment rows.
    pub fn active_len(&self) -> usize {
        self.records
            .iter()
            .filter(|(_, record)| record.active)
            .count()
    }

    /// Whether the table has no row at all.
    pub fn is_empty(&self) -> bool {
        self.records.len() == 0
    }

    /// Looks up a row.
    pub fn get(&self, handle: FragmentHandle) -> Option<&FragmentRecord> {
        self.records.get(handle.0)
    }

    /// Mutably looks up a row.
    pub fn get_mut(&mut self, handle: FragmentHandle) -> Option<&mut FragmentRecord> {
        self.records.get_mut(handle.0)
    }

    /// Iterates over all rows and their handles.
    pub fn iter(&self) -> impl Iterator<Item = (FragmentHandle, &FragmentRecord)> {
        self.records
            .iter()
            .map(|(index, record)| (FragmentHandle(index), record))
    }

    fn insert(&mut self, record: FragmentRecord) -> FragmentHandle {
        FragmentHandle(self.records.insert(record))
    }

    fn retain(&mut self, mut predicate: impl FnMut(FragmentHandle, &mut FragmentRecord) -> bool) {
        self.records
            .retain(|index, record| predicate(FragmentHandle(index), record));
    }
}

/// A body/collider pair that left the active budget and must be removed from the world.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentRemoval {
    /// Attached rigid body to remove, if any.
    pub body: Option<RigidBodyHandle>,
    /// Standalone collider to remove if there is no body.
    pub collider: Option<ColliderHandle>,
}

/// A merge operation recorded by the fragment system.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentMerge {
    /// Source row. `None` for a candidate coalesced before a row was generated.
    pub from: Option<FragmentHandle>,
    /// Row that absorbed the volume.
    pub into: FragmentHandle,
    /// Absorbed volume.
    pub volume: Real,
    /// Whether this happened before source generation.
    pub before_spawn: bool,
}

/// A planned fragment generation after budget and pre-spawn merge decisions.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct PlannedFragment {
    /// Index of the candidate whose body/collider template should be spawned.
    pub candidate_index: usize,
    /// Aggregated volume for this spawn.
    pub volume: Real,
    /// Additional candidates folded into this spawn before body creation.
    pub coalesced_fragments: usize,
}

/// A budget and merge plan computed before generating any body or collider.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct ImpactPlan {
    /// Fragments that may be spawned.
    pub spawns: Vec<PlannedFragment>,
    /// Candidate pieces coalesced before generation.
    pub coalesced_fragments: usize,
    /// Candidate pieces rejected because they were too large to shatter.
    pub oversized_fragments: usize,
    /// Candidate pieces rejected for invalid volume/radius.
    pub invalid_fragments: usize,
    /// Candidate pieces rejected by the active budget or per-impact cap.
    pub budget_rejected_fragments: usize,
    /// Whether the impact impulse passed the generation threshold.
    pub impulse_accepted: bool,
    /// Whether at least one candidate failed because the budget was full.
    pub budget_exhausted: bool,
    /// Volume absorbed into an already-active target, if any.
    pub absorbed_into: Option<FragmentHandle>,
    /// Total volume absorbed into `absorbed_into`.
    pub absorbed_volume: Real,
}

impl ImpactPlan {
    /// Number of fragments this plan will spawn.
    pub fn accepted_count(&self) -> usize {
        self.spawns.len()
    }
}

/// The result of committing an impact through a [`crate::pipeline::PhysicsWorld`].
#[derive(Clone, Debug, Default)]
pub struct ImpactOutcome {
    /// Handles of the active rows generated by the impact.
    pub accepted: Vec<FragmentHandle>,
    /// Candidate pieces folded into existing or planned targets before generation.
    pub coalesced_fragments: usize,
    /// Candidate pieces rejected because they were too large to shatter.
    pub oversized_fragments: usize,
    /// Candidate pieces rejected for invalid volume/radius.
    pub invalid_fragments: usize,
    /// Candidate pieces rejected by the quantity budget.
    pub budget_rejected_fragments: usize,
    /// Whether the impulse was below the generation threshold.
    pub impulse_below_threshold: bool,
    /// Whether the budget (or a per-impact cap) rejected at least one candidate.
    pub budget_exhausted: bool,
    /// Active rows merged while processing this impact.
    pub merges: Vec<FragmentMerge>,
}

/// An imperative single-fragment request.
#[derive(Clone, Debug)]
pub struct FragmentRequest {
    /// Contact impulse magnitude.
    pub impulse: Real,
    /// Volume of the proposed piece.
    pub volume: Real,
    /// World-space center.
    pub center: Vector,
    /// Bounding radius.
    pub radius: Real,
    /// Simulation time at which the piece would be generated.
    pub spawned_at: Real,
}

impl FragmentRequest {
    /// Creates a request.
    pub fn new(
        impulse: Real,
        volume: Real,
        center: Vector,
        radius: Real,
        spawned_at: Real,
    ) -> Self {
        Self {
            impulse,
            volume,
            center,
            radius,
            spawned_at,
        }
    }
}

/// Owns the fragment table, quantity budget, and merge policy.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct FragmentSet {
    /// The fragment-volume-spawn-time-merge-target table.
    pub table: FragmentTable,
    config: FragmentConfig,
    time: Real,
    active_count: usize,
    active_small_count: usize,
    small_handles: Vec<FragmentHandle>,
    large_handles: Vec<FragmentHandle>,
    pending_removals: Vec<FragmentRemoval>,
    next_prune_time: Real,
}

impl Default for FragmentSet {
    fn default() -> Self {
        Self::new(FragmentConfig::default())
    }
}

impl FragmentSet {
    /// Creates an empty fragment system.
    pub fn new(config: FragmentConfig) -> Self {
        Self {
            table: FragmentTable::new(),
            config: config.sanitized(),
            time: 0.0,
            active_count: 0,
            active_small_count: 0,
            small_handles: Vec::new(),
            large_handles: Vec::new(),
            pending_removals: Vec::new(),
            next_prune_time: 0.0,
        }
    }

    /// The current configuration.
    pub fn config(&self) -> &FragmentConfig {
        &self.config
    }

    /// Replaces the configuration. Existing rows are not silently removed; call
    /// [`Self::merge_excess_small`] and [`Self::enforce_budget`] to apply the new limits.
    pub fn set_config(&mut self, config: FragmentConfig) {
        self.config = config.sanitized();
    }

    /// Simulation time tracked by the fragment system.
    pub fn time(&self) -> Real {
        self.time
    }

    /// Advances the fragment clock. This is O(1) and never frees a sleeping fragment.
    ///
    /// Only diagnostic tombstone rows older than `merged_record_lifetime` are pruned, at most
    /// once per simulated second.
    pub fn step(&mut self, dt: Real) {
        self.time += dt;
        if self.time >= self.next_prune_time {
            self.next_prune_time = self.time + 1.0;
            let cutoff = self.time - self.config.merged_record_lifetime;
            self.prune_inactive_rows(cutoff);
        }
    }

    /// Number of active fragment rows currently occupying the quantity budget.
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Iterates over fragment rows that currently occupy the quantity budget.
    pub fn active_fragments(&self) -> impl Iterator<Item = (FragmentHandle, &FragmentRecord)> {
        self.table.iter().filter(|(_, record)| record.active)
    }

    /// Number of active small fragments.
    pub fn active_small_count(&self) -> usize {
        self.active_small_count
    }

    /// Remaining fragment slots in the quantity budget.
    pub fn remaining_capacity(&self) -> usize {
        self.config.max_fragments.saturating_sub(self.active_count)
    }

    /// Whether one more fragment fits in the budget.
    pub fn has_capacity(&self) -> bool {
        self.remaining_capacity() > 0
    }

    /// Checks impulse and size gates plus the quantity budget before generating anything.
    pub fn precheck(
        &self,
        impulse: Real,
        volume: Real,
        radius: Real,
    ) -> Result<(), FragmentRejectReason> {
        if !impulse.is_finite() || impulse.abs() < self.config.min_impulse {
            return Err(FragmentRejectReason::ImpulseBelowThreshold);
        }
        if !volume.is_finite() || volume <= 0.0 || !radius.is_finite() || radius <= 0.0 {
            return Err(FragmentRejectReason::InvalidSize);
        }
        if volume > self.config.max_fragment_volume {
            return Err(FragmentRejectReason::VolumeAboveMaximum);
        }
        if !self.has_capacity() {
            return Err(FragmentRejectReason::BudgetExhausted);
        }
        Ok(())
    }

    /// Inserts a single fragment only if the pre-generation threshold and budget checks pass.
    ///
    /// This is the lightweight, standalone API. It records no body/collider handles; callers that
    /// need physics bodies should use `PhysicsWorld::impact_fragments`, which reserves the same
    /// budget before inserting bodies. If the new small fragment pushes the small count over the
    /// configured limit, it is immediately merged.
    pub fn request_fragment(&mut self, request: FragmentRequest) -> FragmentDecision {
        if let Err(reason) = self.precheck(request.impulse, request.volume, request.radius) {
            return FragmentDecision::Rejected(reason);
        }

        let is_small = request.volume <= self.config.small_fragment_volume;
        if is_small && self.active_small_count >= self.config.max_small_fragments {
            if let Some(target) =
                self.find_merge_target(None, request.center, request.radius, request.volume)
            {
                self.absorb_volume(target, request.volume);
                let source = self.insert_record(
                    None,
                    None,
                    request.volume,
                    request.spawned_at,
                    request.center,
                    request.radius,
                    false,
                );
                if let Some(record) = self.table.get_mut(source) {
                    record.merge_target = Some(target);
                }
                return FragmentDecision::Merged { source, target };
            }
        }

        let handle = self.insert_record(
            None,
            None,
            request.volume,
            request.spawned_at,
            request.center,
            request.radius,
            true,
        );
        let merges = self.merge_excess_small(request.spawned_at);
        if let Some(merge) = merges.iter().find(|m| m.from == Some(handle)) {
            FragmentDecision::Merged {
                source: handle,
                target: merge.into,
            }
        } else {
            FragmentDecision::Spawned(handle)
        }
    }

    /// Plans an impact entirely before any body or collider is created.
    ///
    /// The plan caps the number of accepted raw candidates, coalesces excess small pieces into
    /// already-active or already-planned targets, and only reserves rows that fit the quantity
    /// budget. No allocation is performed by this method beyond the plan's own `spawns` vector.
    pub fn plan_impact(&self, impact: &FragmentImpact) -> ImpactPlan {
        let mut plan = ImpactPlan::default();

        if !impact.impulse.is_finite() || impact.impulse.abs() < self.config.min_impulse {
            plan.impulse_accepted = false;
            return plan;
        }
        plan.impulse_accepted = true;

        let capacity = self.remaining_capacity();
        let mut small_slots = self
            .config
            .max_small_fragments
            .saturating_sub(self.active_small_count);
        let limit = self.config.max_fragments_per_impact;
        let considered = impact.fragments.len().min(limit);
        let mut planned_small_target = None;
        let mut planned_target_for_absorb = None;

        for (candidate_index, candidate) in impact.fragments.iter().take(considered).enumerate() {
            if !candidate.volume.is_finite()
                || candidate.volume <= 0.0
                || !candidate.radius.is_finite()
                || candidate.radius <= 0.0
            {
                plan.invalid_fragments += 1;
                continue;
            }
            if candidate.volume > self.config.max_fragment_volume {
                plan.oversized_fragments += 1;
                continue;
            }

            if candidate.volume <= self.config.small_fragment_volume {
                if small_slots > 0 && plan.spawns.len() < capacity {
                    small_slots -= 1;
                    let spawn_index = plan.spawns.len();
                    planned_small_target = Some(spawn_index);
                    plan.spawns.push(PlannedFragment {
                        candidate_index,
                        volume: candidate.volume,
                        coalesced_fragments: 0,
                    });
                } else if let Some(spawn_index) = planned_small_target {
                    let target = &mut plan.spawns[spawn_index];
                    target.volume += candidate.volume;
                    target.coalesced_fragments += 1;
                    plan.coalesced_fragments += 1;
                } else if let Some(target) =
                    planned_target_for_absorb.or_else(|| self.find_any_active_target(None))
                {
                    planned_target_for_absorb = Some(target);
                    if plan.absorbed_into == Some(target) {
                        plan.absorbed_volume += candidate.volume;
                    } else {
                        plan.absorbed_into = Some(target);
                        plan.absorbed_volume = candidate.volume;
                    }
                    plan.coalesced_fragments += 1;
                } else {
                    plan.budget_rejected_fragments += 1;
                    plan.budget_exhausted = true;
                }
            } else if plan.spawns.len() < capacity {
                plan.spawns.push(PlannedFragment {
                    candidate_index,
                    volume: candidate.volume,
                    coalesced_fragments: 0,
                });
            } else {
                plan.budget_rejected_fragments += 1;
                plan.budget_exhausted = true;
            }
        }

        let unconsidered = impact.fragments.len() - considered;
        if unconsidered > 0 {
            plan.budget_rejected_fragments += unconsidered;
            plan.budget_exhausted = true;
        }
        plan
    }

    /// Merges active small fragments until the small-fragment limit is satisfied.
    ///
    /// Target selection prefers an overlapping large fragment, then the nearest large fragment, then
    /// another small fragment. The victim row keeps its `merge_target` for diagnostics but stops
    /// occupying budget, and its physical body is queued for removal.
    pub fn merge_excess_small(&mut self, now: Real) -> Vec<FragmentMerge> {
        let _ = now;
        let mut merges = Vec::new();
        while self.active_small_count > self.config.max_small_fragments {
            let Some(victim) = self.pop_active_small() else {
                break;
            };
            let Some(victim_record) = self.table.get(victim) else {
                continue;
            };
            let center = victim_record.center;
            let radius = victim_record.radius;
            let volume = victim_record.volume;
            let Some(target) = self.find_merge_target(Some(victim), center, radius, volume) else {
                break;
            };
            if let Some(merge) = self.merge_into(victim, target) {
                merges.push(merge);
            }
        }
        merges
    }

    /// Applies a possibly lowered budget. Small fragments are merged first; if the budget is still
    /// exceeded, oldest active fragments are removed explicitly.
    pub fn enforce_budget(&mut self, now: Real) -> Vec<FragmentMerge> {
        let mut merges = self.merge_excess_small(now);
        while self.active_count > self.config.max_fragments {
            let Some(handle) = self.oldest_active_fragment() else {
                break;
            };
            if let Some(target) = self.find_any_active_target(Some(handle)) {
                if let Some(merge) = self.merge_into(handle, target) {
                    merges.push(merge);
                    continue;
                }
            }
            self.remove_fragment(handle);
        }
        merges
    }

    /// Resolves a chain of merge targets to the currently active row that owns the volume.
    pub fn resolve_merge_target(&self, handle: FragmentHandle) -> Option<FragmentHandle> {
        let mut current = handle;
        let mut hops = 0;
        while let Some(record) = self.table.get(current) {
            if hops > self.table.len() {
                return None;
            }
            match record.merge_target {
                Some(target) => {
                    current = target;
                    hops += 1;
                }
                None => return record.active.then_some(current),
            }
        }
        None
    }

    /// Removes an active fragment from the budget and queues its physical body/collider for
    /// removal. Sleeping state is irrelevant: only this explicit call (or a merge) frees a slot.
    pub fn remove_fragment(&mut self, handle: FragmentHandle) -> bool {
        let Some(record) = self.table.get_mut(handle) else {
            return false;
        };
        if !record.active {
            return false;
        }
        record.active = false;
        record.merge_target = None;
        let removal = FragmentRemoval {
            body: record.body.take(),
            collider: record.collider.take(),
        };
        if removal.body.is_some() || removal.collider.is_some() {
            self.pending_removals.push(removal);
        }
        if record.volume <= self.config.small_fragment_volume {
            self.active_small_count = self.active_small_count.saturating_sub(1);
        }
        self.active_count = self.active_count.saturating_sub(1);
        true
    }

    /// Drains queued body/collider removals.
    pub fn take_pending_removals(&mut self) -> Vec<FragmentRemoval> {
        core::mem::take(&mut self.pending_removals)
    }

    /// Prunes inactive diagnostic rows generated no later than `cutoff`.
    pub fn prune_inactive_rows(&mut self, cutoff: Real) {
        self.table
            .retain(|_, record| record.active || record.spawn_time > cutoff);
    }

    pub(crate) fn commit_spawn(
        &mut self,
        volume: Real,
        spawned_at: Real,
        center: Vector,
        radius: Real,
        body: Option<RigidBodyHandle>,
        collider: Option<ColliderHandle>,
    ) -> FragmentHandle {
        let handle = self.insert_record(body, collider, volume, spawned_at, center, radius, true);
        self.merge_excess_small(spawned_at);
        handle
    }

    pub(crate) fn absorb_existing_volume(&mut self, target: FragmentHandle, volume: Real) {
        self.absorb_volume(target, volume);
    }

    fn insert_record(
        &mut self,
        body: Option<RigidBodyHandle>,
        collider: Option<ColliderHandle>,
        volume: Real,
        spawn_time: Real,
        center: Vector,
        radius: Real,
        active: bool,
    ) -> FragmentHandle {
        let handle = self.table.insert(FragmentRecord {
            body,
            collider,
            volume,
            spawn_time,
            merge_target: None,
            center,
            radius,
            active,
        });
        if active {
            self.active_count += 1;
            if volume <= self.config.small_fragment_volume {
                self.active_small_count += 1;
                self.small_handles.push(handle);
            } else {
                self.large_handles.push(handle);
            }
        }
        handle
    }

    fn pop_active_small(&mut self) -> Option<FragmentHandle> {
        while let Some(handle) = self.small_handles.pop() {
            if self
                .table
                .get(handle)
                .is_some_and(|r| r.active && r.volume <= self.config.small_fragment_volume)
            {
                return Some(handle);
            }
        }
        self.table.iter().find_map(|(handle, record)| {
            (record.active && record.volume <= self.config.small_fragment_volume).then_some(handle)
        })
    }

    fn find_any_active_target(&self, avoid: Option<FragmentHandle>) -> Option<FragmentHandle> {
        for handle in self.large_handles.iter().rev().copied() {
            if Some(handle) != avoid && self.table.get(handle).is_some_and(|record| record.active) {
                return Some(handle);
            }
        }
        for handle in self.small_handles.iter().rev().copied() {
            if Some(handle) != avoid && self.table.get(handle).is_some_and(|record| record.active) {
                return Some(handle);
            }
        }
        self.table
            .iter()
            .find_map(|(handle, record)| (record.active && Some(handle) != avoid).then_some(handle))
    }

    fn find_merge_target(
        &self,
        avoid: Option<FragmentHandle>,
        center: Vector,
        radius: Real,
        _volume: Real,
    ) -> Option<FragmentHandle> {
        let mut overlapping: Option<(FragmentHandle, Real)> = None;
        let mut nearest: Option<(FragmentHandle, Real)> = None;
        let mut inspected = 0;

        for handle in self.large_handles.iter().rev().copied() {
            if inspected >= self.config.merge_search_limit {
                break;
            }
            if Some(handle) == avoid {
                continue;
            }
            let Some(record) = self.table.get(handle) else {
                continue;
            };
            if !record.active || record.volume <= self.config.small_fragment_volume {
                continue;
            }
            inspected += 1;

            let distance = (record.center - center).length();
            if distance <= record.radius + radius
                && overlapping.is_none_or(|(_, best_volume)| record.volume >= best_volume)
            {
                overlapping = Some((handle, record.volume));
            }
            if nearest.is_none_or(|(_, best_distance)| distance < best_distance) {
                nearest = Some((handle, distance));
            }
        }

        if overlapping.is_some() {
            return overlapping.map(|(handle, _)| handle);
        }
        if nearest.is_some() {
            return nearest.map(|(handle, _)| handle);
        }

        for handle in self.small_handles.iter().rev().copied() {
            if Some(handle) == avoid {
                continue;
            }
            let Some(record) = self.table.get(handle) else {
                continue;
            };
            if record.active && record.volume <= self.config.small_fragment_volume {
                return Some(handle);
            }
        }
        None
    }

    fn merge_into(
        &mut self,
        victim: FragmentHandle,
        target: FragmentHandle,
    ) -> Option<FragmentMerge> {
        if victim == target {
            return None;
        }
        let (victim_record, target_record) = self.table.records.get2_mut(victim.0, target.0);
        let victim_record = victim_record?;
        let target_record = target_record?;
        if !victim_record.active || !target_record.active {
            return None;
        }

        let volume = victim_record.volume;
        let victim_was_small = volume <= self.config.small_fragment_volume;
        let target_was_small = target_record.volume <= self.config.small_fragment_volume;
        let removal = FragmentRemoval {
            body: victim_record.body.take(),
            collider: victim_record.collider.take(),
        };
        victim_record.active = false;
        victim_record.merge_target = Some(target);
        target_record.volume += volume;

        if victim_was_small {
            self.active_small_count = self.active_small_count.saturating_sub(1);
        }
        if target_was_small && target_record.volume > self.config.small_fragment_volume {
            self.active_small_count = self.active_small_count.saturating_sub(1);
            self.large_handles.push(target);
        }
        self.active_count = self.active_count.saturating_sub(1);
        if removal.body.is_some() || removal.collider.is_some() {
            self.pending_removals.push(removal);
        }

        Some(FragmentMerge {
            from: Some(victim),
            into: target,
            volume,
            before_spawn: false,
        })
    }

    fn absorb_volume(&mut self, target: FragmentHandle, volume: Real) {
        if let Some(record) = self.table.get_mut(target) {
            if record.active {
                let was_small = record.volume <= self.config.small_fragment_volume;
                record.volume += volume;
                if was_small && record.volume > self.config.small_fragment_volume {
                    self.active_small_count = self.active_small_count.saturating_sub(1);
                    self.large_handles.push(target);
                }
            }
        }
    }

    fn oldest_active_fragment(&self) -> Option<FragmentHandle> {
        self.table
            .iter()
            .filter_map(|(handle, record)| record.active.then_some((handle, record.spawn_time)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(handle, _)| handle)
    }
}
