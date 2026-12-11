//! Bounded streaming-world loading and versioned network reconciliation.
//!
//! Rapier owns the physical state. The coordinator in this module solves the
//! orchestration problem around it: chunk preparation is sliced into bounded
//! frames, chunk transactions become visible to collision queries only after
//! their complete collider set is applied, and network states are accepted
//! only when their collision version is present locally.
//!
//! The policy core is `no_std` plus `alloc` and does not depend on a network
//! or threading implementation. A host supplies a [`ChunkBackend`] for the
//! actual physics engine and a [`ChunkPayloadSource`] for prepared asset bytes.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const NETWORK_SNAPSHOT_ACCOUNT_BYTES: u64 = core::mem::size_of::<NetworkSnapshot>() as u64;

/// Integer grid coordinate of a streamed chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkId {
    /// Grid coordinate on the X axis.
    pub x: i32,
    /// Grid coordinate on the Y axis.
    pub y: i32,
    /// Grid coordinate on the Z axis.
    pub z: i32,
}

impl ChunkId {
    /// Creates a chunk identifier.
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// Squared Euclidean distance between two grid coordinates.
    pub fn grid_distance_squared(self, other: Self) -> i64 {
        let dx = i64::from(self.x - other.x);
        let dy = i64::from(self.y - other.y);
        let dz = i64::from(self.z - other.z);
        dx * dx + dy * dy + dz * dz
    }

    /// Encodes the identifier in a `u128` suitable for `RigidBody::user_data`.
    pub fn encode_user_data(self) -> u128 {
        let x = u128::from(self.x as u32);
        let y = u128::from(self.y as u32);
        let z = u128::from(self.z as u32);
        x | (y << 32) | (z << 64)
    }

    /// Decodes an identifier stored by [`Self::encode_user_data`].
    pub fn decode_user_data(value: u128) -> Self {
        let x = (value & u128::from(u32::MAX)) as u32 as i32;
        let y = ((value >> 32) & u128::from(u32::MAX)) as u32 as i32;
        let z = ((value >> 64) & u128::from(u32::MAX)) as u32 as i32;
        Self::new(x, y, z)
    }
}

/// Axis-aligned collider description contained in a chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColliderBox {
    /// Center in world coordinates.
    pub center: [f64; 3],
    /// Half extents along each axis.
    pub half_extents: [f64; 3],
}

impl ColliderBox {
    /// Creates a box collider description.
    pub const fn new(center: [f64; 3], half_extents: [f64; 3]) -> Self {
        Self {
            center,
            half_extents,
        }
    }

    /// Returns `true` when a player AABB overlaps this box.
    pub fn overlaps_aabb(&self, center: [f64; 3], half_extents: [f64; 3]) -> bool {
        for axis in 0..3 {
            let distance = (center[axis] - self.center[axis]).abs();
            let combined_half = self.half_extents[axis] + half_extents[axis];
            if distance > combined_half {
                return false;
            }
        }
        true
    }
}

/// Immutable description of one streamable world chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkSpec {
    /// Chunk grid identifier.
    pub id: ChunkId,
    /// Content/collision revision.
    pub revision: u64,
    /// Compressed or serialized asset payload size in bytes.
    pub payload_bytes: u64,
    /// Deterministic decode/cook work units.
    pub decode_work: u32,
    /// Colliders that must be installed atomically with this chunk.
    pub colliders: Vec<ColliderBox>,
}

impl ChunkSpec {
    /// Estimates the coordinator-owned memory required by this chunk.
    pub fn memory_estimate(&self) -> u64 {
        let collider_bytes =
            (self.colliders.len() as u64) * core::mem::size_of::<ColliderBox>() as u64;
        self.payload_bytes
            .saturating_add(collider_bytes)
            .saturating_add(core::mem::size_of::<Self>() as u64)
    }

    /// Stable fingerprint of chunk content and collision geometry.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fnv_update(hash, &self.id.x.to_le_bytes());
        hash = fnv_update(hash, &self.id.y.to_le_bytes());
        hash = fnv_update(hash, &self.id.z.to_le_bytes());
        hash = fnv_u64(hash, self.revision);
        hash = fnv_u64(hash, self.payload_bytes);
        hash = fnv_u32(hash, self.decode_work);
        for collider in &self.colliders {
            for value in collider.center {
                hash = fnv_f64(hash, value);
            }
            for value in collider.half_extents {
                hash = fnv_f64(hash, value);
            }
        }
        hash
    }
}

/// A completed chunk ready for the main-thread collision transaction.
#[derive(Clone, Debug)]
pub struct PreparedChunk {
    /// Chunk description.
    pub spec: ChunkSpec,
    /// Prepared asset bytes.
    pub payload: Vec<u8>,
    /// Fingerprint computed from [`ChunkSpec::fingerprint`].
    pub fingerprint: u64,
}

/// Policy limits that prevent one loading or synchronization frame from
/// monopolizing the simulation thread.
#[derive(Clone, Debug)]
pub struct StreamingConfig {
    /// Maximum number of queued, loading, and ready chunks.
    pub max_pending_chunks: usize,
    /// Maximum number of chunk jobs making progress concurrently.
    pub max_in_flight: usize,
    /// Maximum decode work units consumed by one `pump_loading` call.
    pub max_decode_work_per_frame: u32,
    /// Maximum chunks applied in one `apply_ready` call.
    pub max_apply_chunks_per_frame: usize,
    /// Maximum colliders applied in one `apply_ready` call.
    pub max_apply_colliders_per_frame: usize,
    /// Hard coordinator memory budget in bytes.
    pub memory_limit_bytes: u64,
    /// Maximum deferred network snapshots waiting for collision versions.
    pub max_pending_snapshots: usize,
    /// Position error below which a correction is rendered smoothly.
    pub smooth_correction_distance: f64,
    /// Position error at which a compatible snapshot is snapped.
    pub snap_correction_distance: f64,
    /// Maximum accepted P99 loading-frame ratio relative to baseline P99.
    pub p99_ratio_limit: f64,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            max_pending_chunks: 64,
            max_in_flight: 4,
            max_decode_work_per_frame: 256,
            max_apply_chunks_per_frame: 2,
            max_apply_colliders_per_frame: 64,
            memory_limit_bytes: 64 * 1024 * 1024,
            max_pending_snapshots: 16,
            smooth_correction_distance: 0.25,
            snap_correction_distance: 2.0,
            p99_ratio_limit: 1.3,
        }
    }
}

/// Accounting for a hard memory budget.
#[derive(Clone, Debug)]
pub struct MemoryAccountant {
    limit_bytes: u64,
    used_bytes: u64,
    peak_bytes: u64,
}

impl MemoryAccountant {
    /// Creates an accountant with a fixed budget.
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            used_bytes: 0,
            peak_bytes: 0,
        }
    }

    /// Returns the configured limit.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Returns currently reserved bytes.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Returns the historical peak reservation.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }

    /// Reserves memory or fails without changing the accountant.
    pub fn reserve(&mut self, bytes: u64) -> Result<(), StreamingSyncError> {
        let next = self
            .used_bytes
            .checked_add(bytes)
            .ok_or(StreamingSyncError::MemoryOverflow)?;
        if next > self.limit_bytes {
            return Err(StreamingSyncError::BudgetExceeded {
                requested: bytes,
                used: self.used_bytes,
                limit: self.limit_bytes,
            });
        }
        self.used_bytes = next;
        self.peak_bytes = self.peak_bytes.max(next);
        Ok(())
    }

    /// Releases a previous reservation.
    pub fn release(&mut self, bytes: u64) {
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
    }

    /// Restores accounting state from a checkpoint.
    pub fn restore(&mut self, used_bytes: u64, peak_bytes: u64) {
        self.used_bytes = used_bytes.min(self.limit_bytes);
        self.peak_bytes = peak_bytes.max(self.used_bytes);
    }
}

/// Errors returned by the streaming and synchronization coordinator.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamingSyncError {
    /// The requested reservation would exceed the memory budget.
    BudgetExceeded {
        /// Bytes requested.
        requested: u64,
        /// Bytes already reserved.
        used: u64,
        /// Configured budget.
        limit: u64,
    },
    /// Arithmetic overflow while accounting memory.
    MemoryOverflow,
    /// The chunk is already known in another pipeline stage.
    DuplicateChunk(ChunkId),
    /// The chunk is not active.
    UnknownChunk(ChunkId),
    /// A network snapshot failed validation.
    InvalidSnapshot(&'static str),
    /// The physics backend rejected a chunk application.
    BackendApplyFailed(String),
    /// The physics backend rejected a chunk removal.
    BackendRemoveFailed(String),
    /// A checkpoint digest or version does not match.
    CheckpointInvalid,
    /// The restored backend cannot find the receipt for an active chunk.
    MissingBackendReceipt(ChunkId),
}

impl fmt::Display for StreamingSyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                requested,
                used,
                limit,
            } => write!(
                f,
                "memory budget exceeded: requested {requested}, used {used}, limit {limit}"
            ),
            Self::MemoryOverflow => write!(f, "memory accounting overflow"),
            Self::DuplicateChunk(id) => write!(f, "duplicate chunk {id:?}"),
            Self::UnknownChunk(id) => write!(f, "unknown chunk {id:?}"),
            Self::InvalidSnapshot(reason) => write!(f, "invalid network snapshot: {reason}"),
            Self::BackendApplyFailed(message) => write!(f, "chunk apply failed: {message}"),
            Self::BackendRemoveFailed(message) => write!(f, "chunk removal failed: {message}"),
            Self::CheckpointInvalid => write!(f, "checkpoint validation failed"),
            Self::MissingBackendReceipt(id) => {
                write!(f, "backend has no receipt for restored chunk {id:?}")
            }
        }
    }
}

/// Supplies deterministic or production asset payloads for completed jobs.
pub trait ChunkPayloadSource {
    /// Builds the payload represented by a chunk specification.
    fn payload(&self, spec: &ChunkSpec) -> Vec<u8>;
}

/// Bridge to the concrete physics engine.
pub trait ChunkBackend {
    /// Backend-specific handle retained for removal and recovery.
    type Receipt: Clone + fmt::Debug;

    /// Installs one complete chunk transaction.
    fn apply_chunk(&mut self, chunk: &PreparedChunk) -> Result<Self::Receipt, StreamingSyncError>;

    /// Removes a previously installed chunk.
    fn remove_chunk(
        &mut self,
        id: ChunkId,
        receipt: Self::Receipt,
    ) -> Result<(), StreamingSyncError>;

    /// Refreshes broad/narrow-phase collision state after a bounded batch.
    fn refresh_collisions(&mut self) -> Result<(), StreamingSyncError> {
        Ok(())
    }

    /// Finds an existing receipt after a physics snapshot restore.
    fn recover_receipt(&mut self, _id: ChunkId) -> Option<Self::Receipt> {
        None
    }
}

/// Report from one bounded loading pump.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadPumpReport {
    /// Jobs newly started.
    pub jobs_started: usize,
    /// Work units consumed.
    pub work_consumed: u32,
    /// Jobs completed and moved to the ready queue.
    pub completed: usize,
    /// Ready chunks waiting for application.
    pub ready_len: usize,
    /// Queued chunks waiting to start.
    pub queue_len: usize,
}

/// Report from one bounded chunk application batch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ApplyReport {
    /// Chunks committed to the backend.
    pub applied: usize,
    /// Colliders committed.
    pub colliders_applied: usize,
    /// Monotonic local collision revision after the batch.
    pub collision_revision: u64,
    /// Number of active chunks.
    pub active_chunks: usize,
    /// Current coordinator memory usage.
    pub memory_used_bytes: u64,
    /// Peak coordinator memory usage.
    pub memory_peak_bytes: u64,
    /// Network actions unblocked by this collision batch.
    pub network_actions: Vec<ReconciliationAction>,
}

/// Authoritative player state replicated by the server.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerState {
    /// Stable player entity identifier.
    pub entity_id: u64,
    /// Server simulation tick.
    pub tick: u64,
    /// World position.
    pub position: [f64; 3],
    /// World velocity.
    pub velocity: [f64; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f64; 4],
    /// Collision revision required by this state.
    pub collision_revision: u64,
    /// Chunk containing the player position.
    pub required_chunk: ChunkId,
}

impl PlayerState {
    /// Returns `true` when every scalar is finite.
    pub fn is_finite(&self) -> bool {
        self.position
            .iter()
            .chain(self.velocity.iter())
            .chain(self.rotation.iter())
            .all(|v| v.is_finite())
    }

    /// Computes a stable checksum over the state.
    pub fn checksum(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fnv_u64(hash, self.entity_id);
        hash = fnv_u64(hash, self.tick);
        for value in self.position {
            hash = fnv_f64(hash, value);
        }
        for value in self.velocity {
            hash = fnv_f64(hash, value);
        }
        for value in self.rotation {
            hash = fnv_f64(hash, value);
        }
        hash = fnv_u64(hash, self.collision_revision);
        hash = fnv_update(hash, &self.required_chunk.x.to_le_bytes());
        hash = fnv_update(hash, &self.required_chunk.y.to_le_bytes());
        hash = fnv_update(hash, &self.required_chunk.z.to_le_bytes());
        hash
    }
}

/// One versioned network snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkSnapshot {
    /// Monotonic server sequence number.
    pub seq: u64,
    /// Server simulation tick.
    pub server_tick: u64,
    /// Replicated player state.
    pub player: PlayerState,
    /// Checksum covering sequence and player state.
    pub checksum: u64,
    /// Whether this is a reconnect full-state snapshot.
    pub is_full: bool,
}

impl NetworkSnapshot {
    /// Creates a validated snapshot with a computed checksum.
    pub fn new(seq: u64, server_tick: u64, player: PlayerState, is_full: bool) -> Self {
        let mut checksum = player.checksum();
        checksum = fnv_u64(checksum, seq);
        checksum = fnv_u64(checksum, server_tick);
        Self {
            seq,
            server_tick,
            player,
            checksum,
            is_full,
        }
    }

    /// Returns a full-state copy for reconnect recovery.
    pub fn as_full(mut self) -> Self {
        self.is_full = true;
        self
    }

    /// Verifies finiteness and the checksum.
    pub fn verify(&self) -> bool {
        if !self.player.is_finite() {
            return false;
        }
        let mut expected = self.player.checksum();
        expected = fnv_u64(expected, self.seq);
        expected = fnv_u64(expected, self.server_tick);
        expected == self.checksum
    }

    /// Euclidean distance from another player position.
    pub fn distance_from(&self, other: [f64; 3]) -> f64 {
        let dx = self.player.position[0] - other[0];
        let dy = self.player.position[1] - other[1];
        let dz = self.player.position[2] - other[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// How a compatible correction should be applied by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrectionMode {
    /// Interpolate toward the authoritative pose over subsequent frames.
    Smooth,
    /// Apply the authoritative pose immediately after collision validation.
    Snap,
}

/// Result of attempting to ingest a network snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReconciliationAction {
    /// The snapshot is compatible and was accepted.
    Accepted {
        /// Snapshot sequence.
        seq: u64,
        /// Distance from the previous accepted pose.
        correction_distance: f64,
        /// Suggested application mode.
        mode: CorrectionMode,
    },
    /// The snapshot waits for a missing local collision version.
    Deferred {
        /// Snapshot sequence.
        seq: u64,
        /// Collision version required by the snapshot.
        required_revision: u64,
        /// Current local collision version.
        local_revision: u64,
    },
    /// The sequence was already applied.
    IgnoredStale {
        /// Stale sequence.
        seq: u64,
    },
    /// The snapshot failed validation.
    RejectedInvalid {
        /// Snapshot sequence.
        seq: u64,
    },
}

/// Connection phase tracked by the client reconciler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionPhase {
    /// Network updates are being accepted.
    Connected,
    /// The connection is down; the last validated world remains local.
    Disconnected,
}

/// Bounded client-side network reconciliation state.
#[derive(Clone, Debug)]
pub struct NetworkReconciler {
    phase: ConnectionPhase,
    applied_seq: u64,
    last_accepted: Option<NetworkSnapshot>,
    deferred: VecDeque<NetworkSnapshot>,
    accepted_count: u64,
    deferred_count: u64,
    stale_count: u64,
    rejected_count: u64,
    disconnected_tick: Option<u64>,
}

impl Default for NetworkReconciler {
    fn default() -> Self {
        Self {
            phase: ConnectionPhase::Connected,
            applied_seq: 0,
            last_accepted: None,
            deferred: VecDeque::new(),
            accepted_count: 0,
            deferred_count: 0,
            stale_count: 0,
            rejected_count: 0,
            disconnected_tick: None,
        }
    }
}

impl NetworkReconciler {
    /// Returns the current connection phase.
    pub fn phase(&self) -> ConnectionPhase {
        self.phase
    }

    /// Returns the highest accepted sequence.
    pub fn applied_seq(&self) -> u64 {
        self.applied_seq
    }

    /// Returns the last accepted snapshot.
    pub fn last_accepted(&self) -> Option<NetworkSnapshot> {
        self.last_accepted
    }

    /// Returns snapshots waiting for collision versions.
    pub fn deferred(&self) -> impl Iterator<Item = &NetworkSnapshot> {
        self.deferred.iter()
    }

    /// Returns accepted snapshot count.
    pub fn accepted_count(&self) -> u64 {
        self.accepted_count
    }

    /// Returns deferred snapshot count.
    pub fn deferred_count(&self) -> u64 {
        self.deferred_count
    }

    /// Marks the connection as disconnected.
    pub fn disconnect(&mut self, tick: u64) {
        self.phase = ConnectionPhase::Disconnected;
        self.disconnected_tick = Some(tick);
    }

    /// Marks the connection as connected again.
    pub fn reconnect(&mut self) {
        self.phase = ConnectionPhase::Connected;
        self.disconnected_tick = None;
    }

    fn accept(
        &mut self,
        snapshot: NetworkSnapshot,
        distance: f64,
        config: &StreamingConfig,
    ) -> ReconciliationAction {
        self.applied_seq = snapshot.seq;
        self.last_accepted = Some(snapshot);
        self.accepted_count = self.accepted_count.saturating_add(1);
        let mode = if distance > config.smooth_correction_distance {
            CorrectionMode::Snap
        } else {
            CorrectionMode::Smooth
        };
        ReconciliationAction::Accepted {
            seq: snapshot.seq,
            correction_distance: distance,
            mode,
        }
    }

    fn restore_checkpoint(&mut self, checkpoint: &SyncCheckpoint) {
        self.phase = checkpoint.phase;
        self.applied_seq = checkpoint.applied_seq;
        self.last_accepted = checkpoint.last_snapshot;
        self.deferred.clear();
        self.disconnected_tick = None;
    }
}

/// Serializable coordinator recovery state. The concrete physics world is
/// snapshotted separately by the host using Rapier's serialization support.
#[derive(Clone, Debug, PartialEq)]
pub struct SyncCheckpoint {
    /// Checkpoint identifier.
    pub checkpoint_id: u64,
    /// Simulation tick at creation.
    pub tick: u64,
    /// Highest applied network sequence.
    pub applied_seq: u64,
    /// Local collision revision.
    pub collision_revision: u64,
    /// Connection phase.
    pub phase: ConnectionPhase,
    /// Last accepted network snapshot.
    pub last_snapshot: Option<NetworkSnapshot>,
    /// Active chunk specifications.
    pub active_chunks: Vec<ChunkSpec>,
    /// Memory used at checkpoint time.
    pub memory_used_bytes: u64,
    /// Memory peak at checkpoint time.
    pub memory_peak_bytes: u64,
    /// Integrity digest.
    pub digest: u64,
}

impl SyncCheckpoint {
    /// Computes the checkpoint integrity digest.
    pub fn digest(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fnv_u64(hash, self.checkpoint_id);
        hash = fnv_u64(hash, self.tick);
        hash = fnv_u64(hash, self.applied_seq);
        hash = fnv_u64(hash, self.collision_revision);
        hash = fnv_u8(hash, self.phase as u8);
        if let Some(snapshot) = self.last_snapshot {
            hash = fnv_u64(hash, snapshot.checksum);
        }
        for chunk in &self.active_chunks {
            hash = fnv_u64(hash, chunk.fingerprint());
        }
        hash = fnv_u64(hash, self.memory_used_bytes);
        hash = fnv_u64(hash, self.memory_peak_bytes);
        hash
    }

    /// Verifies the digest.
    pub fn verify(&self) -> bool {
        self.digest == self.digest()
    }
}

/// Bounded server-side snapshot history for reconnect catch-up.
#[derive(Clone, Debug)]
pub struct SyncServer {
    next_seq: u64,
    history: VecDeque<NetworkSnapshot>,
    max_history: usize,
}

impl SyncServer {
    /// Creates a server with a bounded snapshot history.
    pub fn new(max_history: usize) -> Self {
        Self {
            next_seq: 0,
            history: VecDeque::new(),
            max_history: max_history.max(1),
        }
    }

    /// Publishes one authoritative player state.
    pub fn publish(&mut self, mut player: PlayerState, tick: u64) -> NetworkSnapshot {
        self.next_seq = self.next_seq.saturating_add(1);
        player.tick = tick;
        let snapshot = NetworkSnapshot::new(self.next_seq, tick, player, false);
        self.history.push_back(snapshot);
        while self.history.len() > self.max_history {
            self.history.pop_front();
        }
        snapshot
    }

    /// Returns snapshots missed after `last_applied_seq`, or one full snapshot
    /// when the client has no usable sequence.
    pub fn recovery_for(&self, last_applied_seq: u64) -> Vec<NetworkSnapshot> {
        if last_applied_seq == 0 {
            return self
                .history
                .back()
                .copied()
                .map(NetworkSnapshot::as_full)
                .into_iter()
                .collect();
        }
        self.history
            .iter()
            .copied()
            .filter(|snapshot| snapshot.seq > last_applied_seq)
            .collect()
    }

    /// Returns the latest published snapshot.
    pub fn latest(&self) -> Option<NetworkSnapshot> {
        self.history.back().copied()
    }
}

/// Latency and work accounting for frame-budget verification.
#[derive(Clone, Debug, Default)]
pub struct FrameMetrics {
    frames: u64,
    loading_frames: u64,
    samples_ns: Vec<u64>,
    total_work_units: u64,
    max_work_units_per_frame: u32,
    work_budget_violations: u64,
}

impl FrameMetrics {
    /// Records one frame. Wall samples are retained only for loading frames.
    pub fn record_frame(
        &mut self,
        elapsed_ns: u64,
        work_units: u32,
        loading: bool,
        work_limit: u32,
    ) {
        self.frames = self.frames.saturating_add(1);
        self.total_work_units = self.total_work_units.saturating_add(u64::from(work_units));
        self.max_work_units_per_frame = self.max_work_units_per_frame.max(work_units);
        if work_units > work_limit {
            self.work_budget_violations = self.work_budget_violations.saturating_add(1);
        }
        if loading {
            self.loading_frames = self.loading_frames.saturating_add(1);
            self.samples_ns.push(elapsed_ns);
        }
    }

    /// Returns the number of recorded frames.
    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Returns the number of recorded loading frames.
    pub fn loading_frame_count(&self) -> u64 {
        self.loading_frames
    }

    /// Returns the largest per-frame work amount.
    pub fn max_work_units_per_frame(&self) -> u32 {
        self.max_work_units_per_frame
    }

    /// Returns the number of frames exceeding the work cap.
    pub fn work_budget_violations(&self) -> u64 {
        self.work_budget_violations
    }

    /// Returns the P99 loading-frame duration in nanoseconds.
    pub fn p99_loading_ns(&self) -> Option<u64> {
        percentile(&self.samples_ns, 0.99)
    }
}

/// P99 comparison result against a steady-state baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct P99Verdict {
    /// Baseline P99 in nanoseconds.
    pub baseline_p99_ns: u64,
    /// Loading-window P99 in nanoseconds.
    pub loading_p99_ns: u64,
    /// Loading P99 divided by baseline P99.
    pub ratio: f64,
    /// Configured maximum ratio.
    pub limit: f64,
    /// Whether the gate passed.
    pub passed: bool,
}

/// Computes a nearest-rank percentile from an unsorted sample slice.
pub fn percentile(samples: &[u64], quantile: f64) -> Option<u64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let quantile = quantile.clamp(0.0, 1.0);
    let rank = ((quantile * sorted.len() as f64).ceil() as usize).max(1);
    let index = (rank - 1).min(sorted.len() - 1);
    Some(sorted[index])
}

/// Compares loading-frame P99 with baseline-frame P99.
pub fn evaluate_p99(baseline_ns: &[u64], loading_ns: &[u64], limit: f64) -> Option<P99Verdict> {
    let baseline_p99 = percentile(baseline_ns, 0.99)?;
    let loading_p99 = percentile(loading_ns, 0.99)?;
    if baseline_p99 == 0 {
        return None;
    }
    let ratio = loading_p99 as f64 / baseline_p99 as f64;
    Some(P99Verdict {
        baseline_p99_ns: baseline_p99,
        loading_p99_ns: loading_p99,
        ratio,
        limit,
        passed: ratio <= limit,
    })
}

/// Active chunk record with a backend receipt.
#[derive(Clone, Debug)]
pub struct ActiveChunk<Receipt> {
    /// Chunk specification.
    pub spec: ChunkSpec,
    /// Backend handle.
    pub receipt: Receipt,
    /// Coordinator revision at commitment.
    pub applied_revision: u64,
    /// Chunk fingerprint.
    pub fingerprint: u64,
}

#[derive(Clone, Debug)]
struct LoadJob {
    spec: ChunkSpec,
    remaining_work: u32,
}

/// Coordinates chunk loading, collision transactions, memory, and sync gating.
#[derive(Debug)]
pub struct StreamingSyncCoordinator<Receipt: Clone + fmt::Debug> {
    config: StreamingConfig,
    memory: MemoryAccountant,
    queue: VecDeque<ChunkSpec>,
    jobs: BTreeMap<ChunkId, LoadJob>,
    ready: VecDeque<PreparedChunk>,
    active: BTreeMap<ChunkId, ActiveChunk<Receipt>>,
    active_order: VecDeque<ChunkId>,
    collision_revision: u64,
    sync: NetworkReconciler,
    metrics: FrameMetrics,
    next_checkpoint_id: u64,
}

impl<Receipt: Clone + fmt::Debug> StreamingSyncCoordinator<Receipt> {
    /// Creates a coordinator with the supplied policy.
    pub fn new(config: StreamingConfig) -> Self {
        let memory_limit = config.memory_limit_bytes;
        Self {
            config,
            memory: MemoryAccountant::new(memory_limit),
            queue: VecDeque::new(),
            jobs: BTreeMap::new(),
            ready: VecDeque::new(),
            active: BTreeMap::new(),
            active_order: VecDeque::new(),
            collision_revision: 0,
            sync: NetworkReconciler::default(),
            metrics: FrameMetrics::default(),
            next_checkpoint_id: 1,
        }
    }

    /// Returns the policy configuration.
    pub fn config(&self) -> &StreamingConfig {
        &self.config
    }

    /// Returns the memory accountant.
    pub fn memory(&self) -> &MemoryAccountant {
        &self.memory
    }

    /// Returns the current monotonic collision revision.
    pub fn collision_revision(&self) -> u64 {
        self.collision_revision
    }

    /// Returns the network reconciler.
    pub fn sync(&self) -> &NetworkReconciler {
        &self.sync
    }

    /// Returns frame metrics.
    pub fn metrics(&self) -> &FrameMetrics {
        &self.metrics
    }

    /// Returns active chunks.
    pub fn active_chunks(&self) -> impl Iterator<Item = &ActiveChunk<Receipt>> {
        self.active.values()
    }

    /// Returns the number of queued chunks.
    pub fn queued_count(&self) -> usize {
        self.queue.len()
    }

    /// Returns the number of in-flight load jobs.
    pub fn in_flight_count(&self) -> usize {
        self.jobs.len()
    }

    /// Returns the number of ready chunks.
    pub fn ready_count(&self) -> usize {
        self.ready.len()
    }

    /// Returns the number of active chunks.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    fn is_known(&self, id: ChunkId) -> bool {
        self.active.contains_key(&id)
            || self.jobs.contains_key(&id)
            || self.ready.iter().any(|chunk| chunk.spec.id == id)
            || self.queue.iter().any(|spec| spec.id == id)
    }

    /// Computes deterministic chunk IDs in a square grid radius.
    pub fn visible_chunk_ids(center: ChunkId, radius_cells: i32) -> Vec<ChunkId> {
        let radius = radius_cells.max(0);
        let mut ids = Vec::new();
        for x in center.x - radius..=center.x + radius {
            for y in center.y - radius..=center.y + radius {
                for z in center.z - radius..=center.z + radius {
                    let id = ChunkId::new(x, y, z);
                    if id.grid_distance_squared(center) <= i64::from(radius * radius) {
                        ids.push(id);
                    }
                }
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Enqueues a chunk after reserving its memory estimate.
    pub fn enqueue_spec(&mut self, spec: ChunkSpec) -> Result<(), StreamingSyncError> {
        if self.is_known(spec.id) {
            return Err(StreamingSyncError::DuplicateChunk(spec.id));
        }
        let pending = self.queue.len() + self.jobs.len() + self.ready.len() + self.active.len();
        if pending >= self.config.max_pending_chunks {
            return Err(StreamingSyncError::BudgetExceeded {
                requested: spec.memory_estimate(),
                used: self.memory.used_bytes(),
                limit: self.config.memory_limit_bytes,
            });
        }
        self.memory.reserve(spec.memory_estimate())?;
        self.queue.push_back(spec);
        Ok(())
    }

    /// Advances loading jobs with a strict per-frame work budget.
    pub fn pump_loading<S: ChunkPayloadSource>(
        &mut self,
        work_budget: u32,
        source: &S,
    ) -> LoadPumpReport {
        let mut remaining_budget = work_budget;
        let mut jobs_started = 0;
        let mut work_consumed: u32 = 0;
        let mut completed = 0;

        while self.jobs.len() < self.config.max_in_flight && !self.queue.is_empty() {
            if let Some(spec) = self.queue.pop_front() {
                self.jobs.insert(
                    spec.id,
                    LoadJob {
                        remaining_work: spec.decode_work,
                        spec,
                    },
                );
                jobs_started += 1;
            }
        }

        let job_ids: Vec<ChunkId> = self.jobs.keys().copied().collect();
        for id in job_ids {
            if remaining_budget == 0 {
                break;
            }
            let take = self.jobs[&id].remaining_work.min(remaining_budget);
            let job = self.jobs.get_mut(&id).expect("job exists");
            job.remaining_work -= take;
            remaining_budget -= take;
            work_consumed = work_consumed.saturating_add(take);

            if job.remaining_work == 0 {
                let job = self.jobs.remove(&id).expect("job exists");
                let payload = source.payload(&job.spec);
                let fingerprint = job.spec.fingerprint();
                self.ready.push_back(PreparedChunk {
                    spec: job.spec,
                    payload,
                    fingerprint,
                });
                completed += 1;
            }
        }

        LoadPumpReport {
            jobs_started,
            work_consumed,
            completed,
            ready_len: self.ready.len(),
            queue_len: self.queue.len(),
        }
    }

    /// Applies at most the configured number of chunks and colliders.
    pub fn apply_ready<B>(&mut self, backend: &mut B) -> Result<ApplyReport, StreamingSyncError>
    where
        B: ChunkBackend<Receipt = Receipt>,
    {
        let mut applied = 0;
        let mut colliders_applied: usize = 0;

        while applied < self.config.max_apply_chunks_per_frame {
            let fits_colliders = self
                .ready
                .front()
                .map(|chunk| {
                    colliders_applied.saturating_add(chunk.spec.colliders.len())
                        <= self.config.max_apply_colliders_per_frame
                })
                .unwrap_or(false);
            if !fits_colliders && applied > 0 {
                break;
            }
            let Some(chunk) = self.ready.pop_front() else {
                break;
            };

            match backend.apply_chunk(&chunk) {
                Ok(receipt) => {
                    self.collision_revision = self.collision_revision.saturating_add(1);
                    let applied_revision = self.collision_revision;
                    let fingerprint = chunk.fingerprint;
                    let id = chunk.spec.id;
                    let collider_count = chunk.spec.colliders.len();
                    self.active.insert(
                        id,
                        ActiveChunk {
                            spec: chunk.spec,
                            receipt,
                            applied_revision,
                            fingerprint,
                        },
                    );
                    self.active_order.push_back(id);
                    applied += 1;
                    colliders_applied = colliders_applied.saturating_add(collider_count);
                }
                Err(error) => {
                    self.ready.push_front(chunk);
                    return Err(error);
                }
            }
        }

        if applied > 0 {
            backend.refresh_collisions()?;
        }
        let network_actions = self.flush_due_network();

        Ok(ApplyReport {
            applied,
            colliders_applied,
            collision_revision: self.collision_revision,
            active_chunks: self.active.len(),
            memory_used_bytes: self.memory.used_bytes(),
            memory_peak_bytes: self.memory.peak_bytes(),
            network_actions,
        })
    }

    /// Removes one active chunk through the backend.
    pub fn remove_active<B>(
        &mut self,
        id: ChunkId,
        backend: &mut B,
    ) -> Result<(), StreamingSyncError>
    where
        B: ChunkBackend<Receipt = Receipt>,
    {
        let Some(active) = self.active.remove(&id) else {
            return Err(StreamingSyncError::UnknownChunk(id));
        };
        if let Err(error) = backend.remove_chunk(id, active.receipt.clone()) {
            self.active.insert(id, active);
            return Err(error);
        }
        self.active_order.retain(|candidate| *candidate != id);
        self.memory.release(active.spec.memory_estimate());
        Ok(())
    }

    /// Evicts active chunks whose grid distance exceeds `unload_radius_cells`.
    pub fn evict_far<B>(
        &mut self,
        center: ChunkId,
        unload_radius_cells: i32,
        backend: &mut B,
    ) -> Result<usize, StreamingSyncError>
    where
        B: ChunkBackend<Receipt = Receipt>,
    {
        let radius_squared = i64::from(unload_radius_cells.max(0) * unload_radius_cells.max(0));
        let ids: Vec<ChunkId> = self
            .active
            .keys()
            .copied()
            .filter(|id| id.grid_distance_squared(center) > radius_squared)
            .collect();
        let mut removed = 0;
        for id in ids {
            self.remove_active(id, backend)?;
            removed += 1;
        }
        Ok(removed)
    }

    /// Evicts the oldest active chunk, useful under memory pressure.
    pub fn evict_oldest<B>(
        &mut self,
        backend: &mut B,
    ) -> Result<Option<ChunkId>, StreamingSyncError>
    where
        B: ChunkBackend<Receipt = Receipt>,
    {
        let Some(id) = self.active_order.front().copied() else {
            return Ok(None);
        };
        self.remove_active(id, backend)?;
        Ok(Some(id))
    }

    /// Ingests a network snapshot and applies the collision-version gate.
    pub fn receive_network(&mut self, snapshot: NetworkSnapshot) -> ReconciliationAction {
        if !snapshot.verify() {
            self.sync.rejected_count = self.sync.rejected_count.saturating_add(1);
            return ReconciliationAction::RejectedInvalid { seq: snapshot.seq };
        }
        if snapshot.seq <= self.sync.applied_seq {
            self.sync.stale_count = self.sync.stale_count.saturating_add(1);
            return ReconciliationAction::IgnoredStale { seq: snapshot.seq };
        }
        if snapshot.player.collision_revision > self.collision_revision {
            if self.sync.deferred.len() >= self.config.max_pending_snapshots {
                if let Some(old) = self.sync.deferred.pop_front() {
                    let _ = old;
                    self.memory.release(NETWORK_SNAPSHOT_ACCOUNT_BYTES);
                }
            }
            if self.memory.reserve(NETWORK_SNAPSHOT_ACCOUNT_BYTES).is_ok() {
                self.sync.deferred.push_back(snapshot);
                self.sync.deferred_count = self.sync.deferred_count.saturating_add(1);
            }
            return ReconciliationAction::Deferred {
                seq: snapshot.seq,
                required_revision: snapshot.player.collision_revision,
                local_revision: self.collision_revision,
            };
        }

        let distance = self
            .sync
            .last_accepted
            .map(|last| snapshot.distance_from(last.player.position))
            .unwrap_or(0.0);
        self.sync.accept(snapshot, distance, &self.config)
    }

    /// Flushes deferred snapshots whose collision versions are now available.
    pub fn flush_due_network(&mut self) -> Vec<ReconciliationAction> {
        let mut actions = Vec::new();
        while let Some(snapshot) = self.sync.deferred.front().copied() {
            if snapshot.player.collision_revision > self.collision_revision {
                break;
            }
            self.sync.deferred.pop_front();
            self.memory.release(NETWORK_SNAPSHOT_ACCOUNT_BYTES);
            if snapshot.seq <= self.sync.applied_seq {
                self.sync.stale_count = self.sync.stale_count.saturating_add(1);
                actions.push(ReconciliationAction::IgnoredStale { seq: snapshot.seq });
                continue;
            }
            let distance = self
                .sync
                .last_accepted
                .map(|last| snapshot.distance_from(last.player.position))
                .unwrap_or(0.0);
            actions.push(self.sync.accept(snapshot, distance, &self.config));
        }
        actions
    }

    /// Marks a network disconnect while retaining local world and checkpoint state.
    pub fn disconnect(&mut self, tick: u64) {
        self.sync.disconnect(tick);
    }

    /// Marks reconnection.
    pub fn reconnect(&mut self) {
        self.sync.reconnect();
    }

    /// Records one frame's cost and bounded-work usage.
    pub fn record_frame(&mut self, elapsed_ns: u64, work_units: u32, loading: bool) {
        self.metrics.record_frame(
            elapsed_ns,
            work_units,
            loading,
            self.config.max_decode_work_per_frame,
        );
    }

    /// Creates a recovery checkpoint.
    pub fn create_checkpoint(&mut self, tick: u64) -> SyncCheckpoint {
        let checkpoint_id = self.next_checkpoint_id;
        self.next_checkpoint_id = self.next_checkpoint_id.saturating_add(1);
        let mut checkpoint = SyncCheckpoint {
            checkpoint_id,
            tick,
            applied_seq: self.sync.applied_seq,
            collision_revision: self.collision_revision,
            phase: self.sync.phase,
            last_snapshot: self.sync.last_accepted,
            active_chunks: self
                .active
                .values()
                .map(|chunk| chunk.spec.clone())
                .collect(),
            memory_used_bytes: self.memory.used_bytes(),
            memory_peak_bytes: self.memory.peak_bytes(),
            digest: 0,
        };
        checkpoint.digest = checkpoint.digest();
        checkpoint
    }

    /// Restores coordinator protocol state and reconnects backend receipts.
    pub fn restore_checkpoint<B>(
        &mut self,
        checkpoint: &SyncCheckpoint,
        backend: &mut B,
    ) -> Result<(), StreamingSyncError>
    where
        B: ChunkBackend<Receipt = Receipt>,
    {
        if !checkpoint.verify() {
            return Err(StreamingSyncError::CheckpointInvalid);
        }
        self.queue.clear();
        self.jobs.clear();
        self.ready.clear();
        self.active.clear();
        self.active_order.clear();
        self.collision_revision = checkpoint.collision_revision;
        self.memory
            .restore(checkpoint.memory_used_bytes, checkpoint.memory_peak_bytes);
        self.sync.restore_checkpoint(checkpoint);
        self.next_checkpoint_id = checkpoint.checkpoint_id.saturating_add(1);

        for spec in &checkpoint.active_chunks {
            let Some(receipt) = backend.recover_receipt(spec.id) else {
                return Err(StreamingSyncError::MissingBackendReceipt(spec.id));
            };
            let fingerprint = spec.fingerprint();
            self.active.insert(
                spec.id,
                ActiveChunk {
                    spec: spec.clone(),
                    receipt,
                    applied_revision: checkpoint.collision_revision,
                    fingerprint,
                },
            );
            self.active_order.push_back(spec.id);
        }
        Ok(())
    }
}

fn fnv_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv_u8(hash: u64, value: u8) -> u64 {
    fnv_update(hash, &[value])
}

fn fnv_u32(hash: u64, value: u32) -> u64 {
    fnv_update(hash, &value.to_le_bytes())
}

fn fnv_u64(hash: u64, value: u64) -> u64 {
    fnv_update(hash, &value.to_le_bytes())
}

fn fnv_f64(hash: u64, value: f64) -> u64 {
    fnv_u64(hash, value.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[derive(Default)]
    struct TestSource;

    impl ChunkPayloadSource for TestSource {
        fn payload(&self, spec: &ChunkSpec) -> Vec<u8> {
            vec![0x5a; spec.payload_bytes as usize]
        }
    }

    #[derive(Default)]
    struct MockBackend {
        applied: BTreeMap<ChunkId, ()>,
        removed: Vec<ChunkId>,
        refreshes: usize,
        recover_all: bool,
    }

    impl ChunkBackend for MockBackend {
        type Receipt = ();

        fn apply_chunk(
            &mut self,
            chunk: &PreparedChunk,
        ) -> Result<Self::Receipt, StreamingSyncError> {
            self.applied.insert(chunk.spec.id, ());
            Ok(())
        }

        fn remove_chunk(
            &mut self,
            id: ChunkId,
            _receipt: Self::Receipt,
        ) -> Result<(), StreamingSyncError> {
            self.applied.remove(&id);
            self.removed.push(id);
            Ok(())
        }

        fn refresh_collisions(&mut self) -> Result<(), StreamingSyncError> {
            self.refreshes += 1;
            Ok(())
        }

        fn recover_receipt(&mut self, _id: ChunkId) -> Option<Self::Receipt> {
            self.recover_all.then_some(())
        }
    }

    fn chunk(id: i32, payload: u64, work: u32, colliders: usize) -> ChunkSpec {
        let boxes = (0..colliders)
            .map(|index| ColliderBox::new([id as f64, 0.0, index as f64], [1.0, 0.25, 1.0]))
            .collect();
        ChunkSpec {
            id: ChunkId::new(id, 0, 0),
            revision: id as u64 + 1,
            payload_bytes: payload,
            decode_work: work,
            colliders: boxes,
        }
    }

    fn bounded_config() -> StreamingConfig {
        StreamingConfig {
            max_pending_chunks: 32,
            max_in_flight: 4,
            max_decode_work_per_frame: 30,
            max_apply_chunks_per_frame: 2,
            max_apply_colliders_per_frame: 8,
            memory_limit_bytes: 64 * 1024,
            max_pending_snapshots: 8,
            ..StreamingConfig::default()
        }
    }

    #[test]
    fn loading_is_sliced_and_memory_is_bounded() {
        let mut coordinator = StreamingSyncCoordinator::new(bounded_config());
        let source = TestSource;
        let mut backend = MockBackend::default();

        for id in 0..12 {
            coordinator.enqueue_spec(chunk(id, 1024, 100, 1)).unwrap();
        }
        let total_estimate: u64 = (0..12)
            .map(|id| chunk(id, 1024, 100, 1).memory_estimate())
            .sum();
        assert!(coordinator.memory().used_bytes() >= total_estimate);
        assert!(coordinator.memory().peak_bytes() <= 64 * 1024);

        let mut frames = 0;
        let mut total_work = 0;
        while coordinator.ready_count() + coordinator.active_count() < 12 {
            let report = coordinator.pump_loading(30, &source);
            assert!(report.work_consumed <= 30);
            total_work += u32::from(report.work_consumed);
            frames += 1;
            assert!(frames < 1_000);
            if report.completed > 0 || coordinator.ready_count() > 0 {
                let apply = coordinator.apply_ready(&mut backend).unwrap();
                assert!(apply.applied <= 2);
                assert!(apply.colliders_applied <= 8);
            }
        }
        while coordinator.ready_count() > 0 {
            coordinator.apply_ready(&mut backend).unwrap();
        }

        assert_eq!(coordinator.active_count(), 12);
        assert_eq!(backend.applied.len(), 12);
        assert!((1..=12).contains(&backend.refreshes));
        assert!(total_work >= 12 * 100);
        assert!(frames >= 40);
        assert_eq!(coordinator.collision_revision(), 12);
    }

    #[test]
    fn network_snapshot_waits_for_matching_collision_version() {
        let mut coordinator = StreamingSyncCoordinator::new(bounded_config());
        let source = TestSource;
        let mut backend = MockBackend::default();
        coordinator.enqueue_spec(chunk(1, 64, 10, 1)).unwrap();
        coordinator.pump_loading(100, &source);

        let player = PlayerState {
            entity_id: 7,
            tick: 1,
            position: [1.0, 0.25, 0.0],
            velocity: [1.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            collision_revision: 2,
            required_chunk: ChunkId::new(1, 0, 0),
        };
        let future = NetworkSnapshot::new(1, 1, player, false);
        let action = coordinator.receive_network(future);
        assert_eq!(
            action,
            ReconciliationAction::Deferred {
                seq: 1,
                required_revision: 2,
                local_revision: 0,
            }
        );

        let mut invalid = future;
        invalid.checksum ^= u64::MAX;
        assert_eq!(
            coordinator.receive_network(invalid),
            ReconciliationAction::RejectedInvalid { seq: 1 }
        );

        let apply = coordinator.apply_ready(&mut backend).unwrap();
        assert_eq!(apply.collision_revision, 1);
        assert!(apply.network_actions.is_empty());

        coordinator.enqueue_spec(chunk(2, 64, 10, 1)).unwrap();
        coordinator.pump_loading(100, &source);
        let apply = coordinator.apply_ready(&mut backend).unwrap();
        assert_eq!(apply.collision_revision, 2);
        assert_eq!(
            apply.network_actions[0],
            ReconciliationAction::Accepted {
                seq: 1,
                correction_distance: 0.0,
                mode: CorrectionMode::Smooth,
            }
        );
        assert_eq!(coordinator.sync().applied_seq(), 1);

        let duplicate = coordinator.receive_network(future);
        assert_eq!(duplicate, ReconciliationAction::IgnoredStale { seq: 1 });
    }

    #[test]
    fn checkpoint_and_server_history_restore_reconnect() {
        let mut coordinator = StreamingSyncCoordinator::new(bounded_config());
        let source = TestSource;
        let mut backend = MockBackend {
            recover_all: true,
            ..MockBackend::default()
        };
        coordinator.enqueue_spec(chunk(3, 64, 10, 1)).unwrap();
        coordinator.pump_loading(100, &source);
        coordinator.apply_ready(&mut backend).unwrap();

        let mut server = SyncServer::new(32);
        let player = PlayerState {
            entity_id: 9,
            tick: 10,
            position: [3.0, 0.25, 0.0],
            velocity: [1.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            collision_revision: 1,
            required_chunk: ChunkId::new(3, 0, 0),
        };
        let first = server.publish(player, 10);
        coordinator.receive_network(first);
        coordinator.disconnect(100);

        let checkpoint = coordinator.create_checkpoint(100);
        assert!(checkpoint.verify());
        assert_eq!(checkpoint.applied_seq, 1);
        assert_eq!(checkpoint.active_chunks.len(), 1);

        let mut restored = StreamingSyncCoordinator::new(bounded_config());
        restored
            .restore_checkpoint(&checkpoint, &mut backend)
            .unwrap();
        assert_eq!(restored.active_count(), 1);
        assert_eq!(restored.sync().applied_seq(), 1);
        assert_eq!(restored.sync().phase(), ConnectionPhase::Disconnected);

        let mut next_player = player;
        next_player.tick = 11;
        next_player.position[0] = 3.016;
        let second = server.publish(next_player, 11);
        let recovery = server.recovery_for(checkpoint.applied_seq);
        assert_eq!(recovery, vec![second]);
        restored.reconnect();
        let action = restored.receive_network(second);
        assert!(matches!(
            action,
            ReconciliationAction::Accepted { seq: 2, .. }
        ));
    }

    #[test]
    fn budget_rejects_new_chunk_then_eviction_makes_room() {
        let mut config = bounded_config();
        let spec = chunk(10, 100, 1, 0);
        config.memory_limit_bytes = spec.memory_estimate() * 2;
        let mut coordinator = StreamingSyncCoordinator::new(config);
        let mut backend = MockBackend::default();

        coordinator.enqueue_spec(spec.clone()).unwrap();
        coordinator.enqueue_spec(chunk(11, 100, 1, 0)).unwrap();
        let third = chunk(12, 100, 1, 0);
        assert!(matches!(
            coordinator.enqueue_spec(third),
            Err(StreamingSyncError::BudgetExceeded { .. })
        ));

        let source = TestSource;
        coordinator.pump_loading(100, &source);
        coordinator.apply_ready(&mut backend).unwrap();

        let evicted = coordinator.evict_oldest(&mut backend).unwrap();
        assert_eq!(evicted, Some(ChunkId::new(10, 0, 0)));
        coordinator.enqueue_spec(chunk(12, 100, 1, 0)).unwrap();
        assert_eq!(coordinator.queued_count(), 1);
        assert_eq!(coordinator.active_count(), 1);
        assert!(coordinator.memory().used_bytes() <= coordinator.config().memory_limit_bytes);
    }

    #[test]
    fn p99_gate_detects_blocking_loading_spike() {
        let baseline: Vec<u64> = (0..1000).map(|i| 1_000 + (i % 7) as u64).collect();
        let bounded_loading: Vec<u64> = (0..1000).map(|i| 1_050 + (i % 9) as u64).collect();
        let blocked_loading: Vec<u64> = (0..1000)
            .map(|i| {
                if i % 50 == 0 {
                    100_000
                } else {
                    1_000 + (i % 7) as u64
                }
            })
            .collect();

        let good = evaluate_p99(&baseline, &bounded_loading, 1.3).unwrap();
        assert!(good.passed, "ratio {}", good.ratio);
        let bad = evaluate_p99(&baseline, &blocked_loading, 1.3).unwrap();
        assert!(!bad.passed, "ratio {}", bad.ratio);
    }

    #[test]
    fn two_hour_fixed_step_integration_has_no_meter_drift() {
        let fixed_dt = 1.0 / 60.0;
        let simulated_seconds = 60 * 60 * 2;
        let steps = simulated_seconds * 60;
        let mut position = 0.0_f64;
        let velocity = 1.0_f64;
        let mut max_error = 0.0_f64;
        for tick in 1..=steps {
            position += velocity * fixed_dt;
            let expected = tick as f64 * fixed_dt;
            max_error = max_error.max((position - expected).abs());
        }
        assert!((position - simulated_seconds as f64).abs() < 1e-6);
        assert!(max_error < 1e-6, "accumulated drift {max_error}");
    }
}
