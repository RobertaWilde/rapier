//! Deterministic client prediction and bounded rollback reconciliation.
//!
//! Rapier owns the physical world. This module implements the networking policy
//! around that world: fixed-tick input history, complete actor state snapshots,
//! validated authority packets, bounded rollback/replay, and a thread-safe
//! packet inbox. The simulation thread is the only thread that calls
//! [`RollbackBackend`]; network threads only enqueue immutable byte packets.
//!
//! The core is `no_std` + `alloc` and does not depend on a particular network
//! stack or threading runtime. The optional `std` inbox provides a mutex-backed
//! queue for host network threads.

extern crate alloc;

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::fmt;

use crate::math::Real;

/// Hard per-frame rollback budget required by the task: 2 milliseconds.
pub const ROLLBACK_FRAME_BUDGET_NS: u64 = 2_000_000;

const WIRE_MAGIC: &[u8; 4] = b"NRB1";
const WIRE_VERSION: u8 = 1;
const CHECKSUM_LEN: usize = 8;

/// Normalized player input for one fixed simulation tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerInput {
    /// Horizontal movement along the world X axis, in `[-1, 1]`.
    pub axis_x: Real,
    /// Horizontal movement along the world Z axis, in `[-1, 1]`.
    pub axis_z: Real,
    /// Whether the jump action is active on this tick.
    pub jump: bool,
    /// Whether the sprint action is active on this tick.
    pub sprint: bool,
}

impl PlayerInput {
    /// Neutral input.
    pub const NEUTRAL: Self = Self {
        axis_x: 0.0,
        axis_z: 0.0,
        jump: false,
        sprint: false,
    };

    /// Full-speed positive X input used by deterministic tests and examples.
    pub fn forward_x() -> Self {
        Self {
            axis_x: 1.0,
            ..Self::NEUTRAL
        }
    }

    /// Clamps analog axes to the valid normalized range.
    pub fn clamped(mut self) -> Self {
        self.axis_x = self.axis_x.clamp(-1.0, 1.0);
        self.axis_z = self.axis_z.clamp(-1.0, 1.0);
        self
    }

    /// Returns `true` when all floating-point fields are finite and normalized.
    pub fn valid(self) -> bool {
        self.axis_x.is_finite()
            && self.axis_z.is_finite()
            && (-1.0..=1.0).contains(&self.axis_x)
            && (-1.0..=1.0).contains(&self.axis_z)
    }
}

/// Complete network-relevant physical state of one controlled actor.
///
/// Position alone is intentionally insufficient. Rollback restores pose, both
/// velocity vectors, sleep state, and the collision-layout epoch so the next
/// Rapier step does not mix a corrected transform with stale dynamics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActorSnapshot {
    /// Stable network entity identifier.
    pub entity_id: u32,
    /// Fixed simulation tick represented by this state.
    pub tick: u64,
    /// World-space translation `[x, y, z]`.
    pub position: [Real; 3],
    /// Unit quaternion `[i, j, k, w]`.
    pub rotation: [Real; 4],
    /// World-space linear velocity `[x, y, z]` in units/second.
    pub linear_velocity: [Real; 3],
    /// World-space angular velocity `[x, y, z]` in radians/second.
    pub angular_velocity: [Real; 3],
    /// Whether the character is supported by a contact.
    pub grounded: bool,
    /// Whether the rigid body is sleeping.
    pub sleeping: bool,
    /// Collision/geometry revision that this state was simulated against.
    pub collision_epoch: u64,
}

impl ActorSnapshot {
    /// Creates an identity-at-origin snapshot for tests and backends.
    pub fn neutral(entity_id: u32, tick: u64, collision_epoch: u64) -> Self {
        Self {
            entity_id,
            tick,
            position: [0.0, 0.5, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            grounded: false,
            sleeping: false,
            collision_epoch,
        }
    }

    /// Computes a stable FNV-1a digest of the canonical state fields.
    pub fn checksum(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        hash_update_u32(&mut hash, self.entity_id);
        hash_update_u64(&mut hash, self.tick);
        for value in self.position {
            hash_update_bytes(&mut hash, &value.to_le_bytes());
        }
        for value in self.rotation {
            hash_update_bytes(&mut hash, &value.to_le_bytes());
        }
        for value in self.linear_velocity {
            hash_update_bytes(&mut hash, &value.to_le_bytes());
        }
        for value in self.angular_velocity {
            hash_update_bytes(&mut hash, &value.to_le_bytes());
        }
        hash_update_u8(&mut hash, u8::from(self.grounded));
        hash_update_u8(&mut hash, u8::from(self.sleeping));
        hash_update_u64(&mut hash, self.collision_epoch);
        hash
    }
}

/// One predicted fixed tick stored in the bounded rollback history.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictionFrame {
    /// State tick after applying [`Self::input`].
    pub tick: u64,
    /// Predicted complete actor state after the step.
    pub state: ActorSnapshot,
    /// Input used to advance from tick `tick - 1` to `tick`.
    pub input: PlayerInput,
}

/// Versioned authoritative state received from the server.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthorityPacket {
    /// Monotonic packet sequence used to suppress duplicates and reordering.
    pub sequence: u64,
    /// Last client input tick acknowledged by the server.
    pub ack_tick: u64,
    /// Authoritative simulation tick; must equal `state.tick`.
    pub server_tick: u64,
    /// Authoritative actor state at [`Self::server_tick`].
    pub state: ActorSnapshot,
}

/// Bounded policy and budget configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RollbackConfig {
    /// Maximum number of predicted frames retained in the ring history.
    pub history_capacity: usize,
    /// Maximum number of input frames replayed by one rollback.
    pub max_replay_steps: usize,
    /// Maximum raw packets retained by a host inbox before dropping oldest.
    pub packet_capacity: usize,
    /// Maximum age, in ticks, of a correction that may use local history.
    pub max_packet_age_ticks: u64,
    /// Entity managed by this coordinator.
    pub entity_id: u32,
    /// Expected collision-layout revision.
    pub collision_epoch: u64,
    /// Maximum accepted distance between predicted and authoritative state.
    pub max_correction_distance: Real,
    /// Maximum accepted linear speed in units/second.
    pub max_linear_speed: Real,
    /// Maximum accepted angular speed in radians/second.
    pub max_angular_speed: Real,
    /// Rollback wall-clock budget in nanoseconds.
    pub timing_budget_ns: u64,
}

impl Default for RollbackConfig {
    fn default() -> Self {
        Self {
            history_capacity: 192,
            max_replay_steps: 96,
            packet_capacity: 256,
            max_packet_age_ticks: 240,
            entity_id: 1,
            collision_epoch: 1,
            max_correction_distance: 12.0,
            max_linear_speed: 80.0,
            max_angular_speed: 120.0,
            timing_budget_ns: ROLLBACK_FRAME_BUDGET_NS,
        }
    }
}

/// Errors that can occur while decoding a wire packet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PacketError {
    /// The byte stream ended before the fixed packet was complete.
    Truncated,
    /// The magic bytes do not identify this protocol.
    BadMagic,
    /// The protocol version is not supported.
    UnsupportedVersion(u8),
    /// The length does not match the decoder's exact-frame expectation.
    WrongLength {
        /// Expected number of bytes.
        expected: usize,
        /// Actual number of bytes.
        actual: usize,
    },
    /// The FNV checksum does not match the payload.
    BadChecksum {
        /// Checksum stored in the packet.
        expected: u64,
        /// Checksum recomputed from the payload.
        actual: u64,
    },
}

impl fmt::Display for PacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "truncated network rollback packet"),
            Self::BadMagic => write!(f, "bad network rollback packet magic"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported network rollback packet version {version}")
            }
            Self::WrongLength { expected, actual } => {
                write!(f, "wrong packet length: expected {expected}, got {actual}")
            }
            Self::BadChecksum { expected, actual } => {
                write!(f, "bad packet checksum: expected {expected}, got {actual}")
            }
        }
    }
}

/// Semantic validation failure for an actor state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StateValidation {
    /// One or more numeric fields are NaN or infinite.
    NonFinite,
    /// The quaternion is not close to unit length.
    BadQuaternion {
        /// Squared quaternion norm.
        norm_sq: Real,
    },
    /// Linear velocity exceeds the configured sane maximum.
    LinearSpeedTooHigh {
        /// Squared linear speed.
        speed_sq: Real,
        /// Configured squared limit.
        limit_sq: Real,
    },
    /// Angular velocity exceeds the configured sane maximum.
    AngularSpeedTooHigh {
        /// Squared angular speed.
        speed_sq: Real,
        /// Configured squared limit.
        limit_sq: Real,
    },
}

impl fmt::Display for StateValidation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => write!(f, "actor state contains non-finite values"),
            Self::BadQuaternion { norm_sq } => {
                write!(
                    f,
                    "actor rotation is not normalized: norm squared {norm_sq}"
                )
            }
            Self::LinearSpeedTooHigh { speed_sq, limit_sq } => {
                write!(f, "linear speed squared {speed_sq} exceeds {limit_sq}")
            }
            Self::AngularSpeedTooHigh { speed_sq, limit_sq } => {
                write!(f, "angular speed squared {speed_sq} exceeds {limit_sq}")
            }
        }
    }
}

/// Reason a packet or rollback request was safely ignored.
#[derive(Clone, Debug, PartialEq)]
pub enum RejectReason {
    /// Raw bytes failed decoding or checksum validation.
    MalformedPacket(PacketError),
    /// A packet sequence is not newer than the last processed sequence.
    StaleSequence {
        /// Received sequence.
        sequence: u64,
        /// Last accepted sequence.
        last: u64,
    },
    /// An exact duplicate sequence was received.
    DuplicateSequence(u64),
    /// The packet addresses another entity.
    UnknownEntity {
        /// Coordinator entity.
        expected: u32,
        /// Packet entity.
        actual: u32,
    },
    /// The packet was simulated against a different collision layout.
    CollisionEpochMismatch {
        /// Local collision epoch.
        expected: u64,
        /// Packet collision epoch.
        actual: u64,
    },
    /// Packet header tick and embedded state tick disagree.
    InconsistentTicks {
        /// Packet server tick.
        packet_tick: u64,
        /// Actor state tick.
        state_tick: u64,
    },
    /// The correction targets a tick in the future.
    FutureTick {
        /// Requested target tick.
        target: u64,
        /// Current predicted tick.
        current: u64,
    },
    /// The target tick has been evicted from bounded history.
    StaleHistory {
        /// Requested target tick.
        target: u64,
        /// Oldest retained tick.
        oldest: u64,
    },
    /// A required tick is missing from the contiguous history.
    MissingHistoryTicks(u64),
    /// Replaying the correction would exceed the bounded replay budget.
    ReplayTooLarge {
        /// Required replay steps.
        steps: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// The packet is older than the accepted correction window.
    PacketTooOld {
        /// Packet age in ticks.
        age: u64,
        /// Maximum accepted age.
        limit: u64,
    },
    /// The actor state failed semantic validation.
    InvalidState(StateValidation),
    /// The authoritative pose is too far from the local predicted pose.
    ImpossibleCorrection {
        /// Squared correction distance.
        distance_sq: Real,
        /// Squared configured distance limit.
        limit_sq: Real,
    },
    /// A predicted frame was inserted out of tick order.
    OutOfOrderFrame {
        /// Incoming frame tick.
        incoming: u64,
        /// Latest stored frame tick.
        latest: u64,
    },
}

impl fmt::Display for RejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedPacket(error) => write!(f, "{error}"),
            Self::StaleSequence { sequence, last } => {
                write!(f, "stale packet sequence {sequence} after {last}")
            }
            Self::DuplicateSequence(sequence) => {
                write!(f, "duplicate packet sequence {sequence}")
            }
            Self::UnknownEntity { expected, actual } => {
                write!(f, "unknown entity {actual}; coordinator manages {expected}")
            }
            Self::CollisionEpochMismatch { expected, actual } => {
                write!(
                    f,
                    "collision epoch mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InconsistentTicks {
                packet_tick,
                state_tick,
            } => write!(
                f,
                "inconsistent ticks: packet {packet_tick}, state {state_tick}"
            ),
            Self::FutureTick { target, current } => {
                write!(f, "future rollback target {target} after current {current}")
            }
            Self::StaleHistory { target, oldest } => {
                write!(f, "rollback target {target} is older than history {oldest}")
            }
            Self::MissingHistoryTicks(tick) => write!(f, "missing history tick {tick}"),
            Self::ReplayTooLarge { steps, limit } => {
                write!(f, "rollback requires {steps} replays; limit is {limit}")
            }
            Self::PacketTooOld { age, limit } => {
                write!(f, "packet age {age} ticks exceeds limit {limit}")
            }
            Self::InvalidState(error) => write!(f, "{error}"),
            Self::ImpossibleCorrection {
                distance_sq,
                limit_sq,
            } => write!(
                f,
                "impossible correction distance squared {distance_sq} > {limit_sq}"
            ),
            Self::OutOfOrderFrame { incoming, latest } => {
                write!(f, "out-of-order frame {incoming} after {latest}")
            }
        }
    }
}

/// One input replay step selected by a rollback plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayStep {
    /// State tick produced by this step.
    pub tick: u64,
    /// Recorded input to replay.
    pub input: PlayerInput,
}

/// A validated, bounded rollback ready for the simulation backend.
#[derive(Clone, Debug, PartialEq)]
pub struct RollbackPlan {
    /// Source packet sequence.
    pub packet_sequence: u64,
    /// Tick whose authoritative state is restored.
    pub target_tick: u64,
    /// Current predicted tick before rollback.
    pub current_tick: u64,
    /// Complete authoritative state to restore.
    pub target_state: ActorSnapshot,
    /// Inputs to replay in tick order.
    pub replay: Vec<ReplayStep>,
}

impl RollbackPlan {
    /// Number of physics steps required after restoring the target state.
    pub fn replay_steps(&self) -> usize {
        self.replay.len()
    }
}

/// Result of applying one rollback plan to the physics backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackReport {
    /// Source packet sequence.
    pub packet_sequence: u64,
    /// Restored authoritative tick.
    pub target_tick: u64,
    /// Current tick at reconciliation time.
    pub current_tick: u64,
    /// Number of replayed steps.
    pub replay_steps: usize,
    /// Monotonic rollback generation.
    pub generation: u64,
}

/// Aggregated bounded counters for long-running sessions and budget checks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RollbackMetrics {
    /// Decoded packets accepted into reconciliation.
    pub packets_accepted: u64,
    /// Packets ignored for any reason.
    pub packets_ignored: u64,
    /// Raw packets that failed decoding/checksum.
    pub invalid_packets: u64,
    /// Duplicate or stale sequence packets.
    pub duplicate_packets: u64,
    /// Corrections rejected because history was too old or replay too large.
    pub stale_corrections: u64,
    /// Collision-epoch mismatches.
    pub epoch_mismatches: u64,
    /// Impossible/semantically invalid corrections.
    pub invalid_corrections: u64,
    /// Successful rollback executions.
    pub rollbacks_applied: u64,
    /// Total replayed fixed steps across all rollbacks.
    pub replay_steps_total: u64,
    /// Largest replay count in one rollback.
    pub replay_steps_max: usize,
    /// Largest observed rollback execution time in nanoseconds.
    pub max_rollback_ns: u64,
    /// Last observed rollback execution time in nanoseconds.
    pub last_rollback_ns: u64,
    /// Number of rollbacks that exceeded the configured time budget.
    pub budget_violations: u64,
    /// Maximum history length observed.
    pub history_peak_len: usize,
}

impl RollbackMetrics {
    /// Records a host-measured rollback duration and updates budget counters.
    pub fn record_rollback_ns(&mut self, nanos: u64, budget_ns: u64) {
        self.last_rollback_ns = nanos;
        self.max_rollback_ns = self.max_rollback_ns.max(nanos);
        if nanos > budget_ns {
            self.budget_violations += 1;
        }
    }
}

/// Host-provided bridge to the actual physics engine.
///
/// Implementations must operate only on the simulation thread. Restore must copy
/// the complete actor physics state, not just the rendered transform.
pub trait RollbackBackend {
    /// Restores the complete actor state at the rollback target tick.
    fn restore_actor(&mut self, state: &ActorSnapshot);

    /// Advances one fixed tick with a recorded input and returns the resulting
    /// complete actor state at `next_tick`.
    fn step_input(&mut self, input: &PlayerInput, next_tick: u64) -> ActorSnapshot;
}

/// Deterministic client prediction history and rollback coordinator.
#[derive(Debug)]
pub struct RollbackCoordinator {
    config: RollbackConfig,
    history: VecDeque<PredictionFrame>,
    last_sequence: Option<u64>,
    current_tick: u64,
    generation: u64,
    metrics: RollbackMetrics,
}

impl RollbackCoordinator {
    /// Creates a coordinator with the supplied bounded configuration.
    pub fn new(config: RollbackConfig) -> Self {
        Self {
            config,
            history: VecDeque::new(),
            last_sequence: None,
            current_tick: 0,
            generation: 0,
            metrics: RollbackMetrics::default(),
        }
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &RollbackConfig {
        &self.config
    }

    /// Returns accumulated metrics.
    pub fn metrics(&self) -> &RollbackMetrics {
        &self.metrics
    }

    /// Returns a mutable metrics handle for host-reported timing.
    pub fn metrics_mut(&mut self) -> &mut RollbackMetrics {
        &mut self.metrics
    }

    /// Updates the collision-layout revision expected by future packets.
    pub fn set_collision_epoch(&mut self, epoch: u64) {
        self.config.collision_epoch = epoch;
    }

    /// Current completed prediction tick.
    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    /// Number of retained history frames.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Oldest retained tick, if history is non-empty.
    pub fn oldest_tick(&self) -> Option<u64> {
        self.history.front().map(|frame| frame.tick)
    }

    /// Newest retained tick, if history is non-empty.
    pub fn newest_tick(&self) -> Option<u64> {
        self.history.back().map(|frame| frame.tick)
    }

    /// Returns the frame for a tick. Linear search is bounded by the ring size.
    pub fn frame_at(&self, tick: u64) -> Option<&PredictionFrame> {
        self.history.iter().find(|frame| frame.tick == tick)
    }

    /// Approximate stable memory used by the history ring, in bytes.
    pub fn estimated_history_bytes(&self) -> usize {
        let frame_size = core::mem::size_of::<PredictionFrame>();
        self.history.capacity() * frame_size
    }

    /// Records one predicted fixed frame and evicts the oldest when bounded.
    pub fn record_frame(&mut self, frame: PredictionFrame) -> Result<(), RejectReason> {
        if frame.state.entity_id != self.config.entity_id {
            return Err(RejectReason::UnknownEntity {
                expected: self.config.entity_id,
                actual: frame.state.entity_id,
            });
        }

        if let Some(latest) = self.history.back() {
            if frame.tick < latest.tick {
                return Err(RejectReason::OutOfOrderFrame {
                    incoming: frame.tick,
                    latest: latest.tick,
                });
            }
            if frame.tick == latest.tick {
                *self.history.back_mut().expect("history is non-empty") = frame;
                self.current_tick = self.current_tick.max(frame.tick);
                return Ok(());
            }
        }

        self.current_tick = self.current_tick.max(frame.tick);
        if self.history.len() >= self.config.history_capacity {
            self.history.pop_front();
        }
        self.history.push_back(frame);
        self.metrics.history_peak_len = self.metrics.history_peak_len.max(self.history.len());
        Ok(())
    }

    /// Records host-measured time for the most recent `process_*` call.
    pub fn record_rollback_ns(&mut self, nanos: u64) {
        self.metrics
            .record_rollback_ns(nanos, self.config.timing_budget_ns);
    }

    /// Validates a packet and builds its bounded rollback plan.
    pub fn build_plan(&self, packet: &AuthorityPacket) -> Result<RollbackPlan, RejectReason> {
        if packet.state.entity_id != self.config.entity_id {
            return Err(RejectReason::UnknownEntity {
                expected: self.config.entity_id,
                actual: packet.state.entity_id,
            });
        }

        if packet.server_tick != packet.state.tick {
            return Err(RejectReason::InconsistentTicks {
                packet_tick: packet.server_tick,
                state_tick: packet.state.tick,
            });
        }

        if packet.state.collision_epoch != self.config.collision_epoch {
            return Err(RejectReason::CollisionEpochMismatch {
                expected: self.config.collision_epoch,
                actual: packet.state.collision_epoch,
            });
        }

        validate_actor_state(&packet.state, &self.config)?;

        let target_tick = packet.server_tick;
        let current_tick = self.current_tick;
        if target_tick > current_tick {
            return Err(RejectReason::FutureTick {
                target: target_tick,
                current: current_tick,
            });
        }

        if self.frame_at(target_tick).is_none() {
            return Err(RejectReason::StaleHistory {
                target: target_tick,
                oldest: self.oldest_tick().unwrap_or(target_tick),
            });
        }

        let age = current_tick.saturating_sub(target_tick);
        if age > self.config.max_packet_age_ticks {
            return Err(RejectReason::PacketTooOld {
                age,
                limit: self.config.max_packet_age_ticks,
            });
        }

        let mut replay = Vec::new();
        for tick in target_tick + 1..=current_tick {
            let frame = self
                .frame_at(tick)
                .ok_or(RejectReason::MissingHistoryTicks(tick))?;
            replay.push(ReplayStep {
                tick,
                input: frame.input,
            });
        }

        if replay.len() > self.config.max_replay_steps {
            return Err(RejectReason::ReplayTooLarge {
                steps: replay.len(),
                limit: self.config.max_replay_steps,
            });
        }

        let predicted = self
            .frame_at(target_tick)
            .expect("target frame existence checked above");
        let dx = packet.state.position[0] - predicted.state.position[0];
        let dy = packet.state.position[1] - predicted.state.position[1];
        let dz = packet.state.position[2] - predicted.state.position[2];
        let distance_sq = dx * dx + dy * dy + dz * dz;
        let limit_sq = self.config.max_correction_distance * self.config.max_correction_distance;
        if distance_sq > limit_sq {
            return Err(RejectReason::ImpossibleCorrection {
                distance_sq,
                limit_sq,
            });
        }

        Ok(RollbackPlan {
            packet_sequence: packet.sequence,
            target_tick,
            current_tick,
            target_state: packet.state,
            replay,
        })
    }

    /// Executes a validated plan against the simulation-thread backend and
    /// replaces replayed history states with the backend's physical results.
    pub fn execute_plan<B: RollbackBackend>(
        &mut self,
        plan: &RollbackPlan,
        backend: &mut B,
    ) -> RollbackReport {
        backend.restore_actor(&plan.target_state);

        for step in &plan.replay {
            let next_state = backend.step_input(&step.input, step.tick);
            if let Some(frame) = self
                .history
                .iter_mut()
                .find(|frame| frame.tick == step.tick)
            {
                frame.state = next_state;
            }
        }

        if let Some(frame) = self
            .history
            .iter_mut()
            .find(|frame| frame.tick == plan.target_tick)
        {
            frame.state = plan.target_state;
        }

        self.generation = self.generation.wrapping_add(1);
        self.metrics.rollbacks_applied = self.metrics.rollbacks_applied.wrapping_add(1);
        self.metrics.replay_steps_total = self
            .metrics
            .replay_steps_total
            .wrapping_add(plan.replay_steps().try_into().unwrap_or(u64::MAX));
        self.metrics.replay_steps_max = self.metrics.replay_steps_max.max(plan.replay_steps());

        RollbackReport {
            packet_sequence: plan.packet_sequence,
            target_tick: plan.target_tick,
            current_tick: plan.current_tick,
            replay_steps: plan.replay_steps(),
            generation: self.generation,
        }
    }

    /// Validates, plans, and applies one decoded authoritative packet.
    pub fn process_packet<B: RollbackBackend>(
        &mut self,
        packet: AuthorityPacket,
        backend: &mut B,
    ) -> RollbackOutcome {
        if let Some(last_sequence) = self.last_sequence {
            if packet.sequence <= last_sequence {
                self.metrics.packets_ignored = self.metrics.packets_ignored.wrapping_add(1);
                self.metrics.duplicate_packets = self.metrics.duplicate_packets.wrapping_add(1);
                let reason = if packet.sequence == last_sequence {
                    RejectReason::DuplicateSequence(packet.sequence)
                } else {
                    RejectReason::StaleSequence {
                        sequence: packet.sequence,
                        last: last_sequence,
                    }
                };
                return RollbackOutcome::Ignored { reason };
            }
        }

        let plan = match self.build_plan(&packet) {
            Ok(plan) => plan,
            Err(reason) => {
                self.metrics.packets_ignored = self.metrics.packets_ignored.wrapping_add(1);
                note_rejection(&mut self.metrics, &reason);
                return RollbackOutcome::Ignored { reason };
            }
        };

        self.last_sequence = Some(packet.sequence);
        let report = self.execute_plan(&plan, backend);
        self.metrics.packets_accepted = self.metrics.packets_accepted.wrapping_add(1);
        RollbackOutcome::Applied(report)
    }

    /// Decodes raw network bytes and processes the packet, ignoring bad bytes.
    pub fn process_raw<B: RollbackBackend>(
        &mut self,
        bytes: &[u8],
        backend: &mut B,
    ) -> RollbackOutcome {
        match decode_packet(bytes) {
            Ok(packet) => self.process_packet(packet, backend),
            Err(error) => {
                self.metrics.packets_ignored = self.metrics.packets_ignored.wrapping_add(1);
                self.metrics.invalid_packets = self.metrics.invalid_packets.wrapping_add(1);
                RollbackOutcome::Ignored {
                    reason: RejectReason::MalformedPacket(error),
                }
            }
        }
    }
}

/// Outcome of processing one network packet.
#[derive(Clone, Debug, PartialEq)]
pub enum RollbackOutcome {
    /// A rollback and bounded replay was applied.
    Applied(RollbackReport),
    /// The packet was safely ignored for the stated reason.
    Ignored {
        /// Machine-readable rejection reason.
        reason: RejectReason,
    },
}

impl RollbackOutcome {
    /// Returns `true` if a rollback was applied.
    pub fn applied(&self) -> bool {
        matches!(self, Self::Applied(_))
    }

    /// Returns `true` if the packet was ignored.
    pub fn is_ignored(&self) -> bool {
        matches!(self, Self::Ignored { .. })
    }

    /// Returns the applied report, if any.
    pub fn report(&self) -> Option<RollbackReport> {
        match self {
            Self::Applied(report) => Some(*report),
            Self::Ignored { .. } => None,
        }
    }
}

fn note_rejection(metrics: &mut RollbackMetrics, reason: &RejectReason) {
    match reason {
        RejectReason::CollisionEpochMismatch { .. } => {
            metrics.epoch_mismatches = metrics.epoch_mismatches.wrapping_add(1);
        }
        RejectReason::InvalidState(_) | RejectReason::ImpossibleCorrection { .. } => {
            metrics.invalid_corrections = metrics.invalid_corrections.wrapping_add(1);
        }
        RejectReason::StaleHistory { .. }
        | RejectReason::PacketTooOld { .. }
        | RejectReason::ReplayTooLarge { .. }
        | RejectReason::MissingHistoryTicks(_) => {
            metrics.stale_corrections = metrics.stale_corrections.wrapping_add(1);
        }
        _ => {}
    }
}

fn validate_actor_state(
    state: &ActorSnapshot,
    config: &RollbackConfig,
) -> Result<(), RejectReason> {
    let all_finite = state
        .position
        .iter()
        .chain(state.rotation.iter())
        .chain(
            state
                .linear_velocity
                .iter()
                .chain(state.angular_velocity.iter()),
        )
        .all(|value| value.is_finite());
    if !all_finite || !PlayerInput::NEUTRAL.valid() {
        return Err(RejectReason::InvalidState(StateValidation::NonFinite));
    }

    let [qx, qy, qz, qw] = state.rotation;
    let norm_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    let one: Real = 1.0;
    let quat_tolerance: Real = 1.0e-3;
    if (norm_sq - one).abs() > quat_tolerance {
        return Err(RejectReason::InvalidState(StateValidation::BadQuaternion {
            norm_sq,
        }));
    }

    let [vx, vy, vz] = state.linear_velocity;
    let speed_sq = vx * vx + vy * vy + vz * vz;
    let limit_sq = config.max_linear_speed * config.max_linear_speed;
    if speed_sq > limit_sq {
        return Err(RejectReason::InvalidState(
            StateValidation::LinearSpeedTooHigh { speed_sq, limit_sq },
        ));
    }

    let [wx, wy, wz] = state.angular_velocity;
    let angular_sq = wx * wx + wy * wy + wz * wz;
    let angular_limit_sq = config.max_angular_speed * config.max_angular_speed;
    if angular_sq > angular_limit_sq {
        return Err(RejectReason::InvalidState(
            StateValidation::AngularSpeedTooHigh {
                speed_sq: angular_sq,
                limit_sq: angular_limit_sq,
            },
        ));
    }

    Ok(())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn hash_update_u8(hash: &mut u64, value: u8) {
    *hash ^= u64::from(value);
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn hash_update_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        hash_update_u8(hash, *byte);
    }
}

fn hash_update_u32(hash: &mut u64, value: u32) {
    for byte in value.to_le_bytes() {
        hash_update_u8(hash, byte);
    }
}

fn hash_update_u64(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        hash_update_u8(hash, byte);
    }
}

struct PacketWriter {
    bytes: Vec<u8>,
}

impl PacketWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(192),
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn write_u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_real(&mut self, value: Real) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn write_real_array<const N: usize>(&mut self, values: [Real; N]) {
        for value in values {
            self.write_real(value);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        let checksum = fnv1a(&self.bytes);
        self.write_u64(checksum);
        self.bytes
    }
}

struct PacketReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> PacketReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], PacketError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or(PacketError::Truncated)?;
        if end > self.bytes.len() {
            return Err(PacketError::Truncated);
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, PacketError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, PacketError> {
        let bytes = self.take(core::mem::size_of::<u32>())?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("four bytes")))
    }

    fn read_u64(&mut self) -> Result<u64, PacketError> {
        let bytes = self.take(core::mem::size_of::<u64>())?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
    }

    fn read_real(&mut self) -> Result<Real, PacketError> {
        let mut encoded = [0u8; core::mem::size_of::<Real>()];
        let bytes = self.take(core::mem::size_of::<Real>())?;
        encoded.copy_from_slice(bytes);
        Ok(Real::from_le_bytes(encoded))
    }

    fn read_real_array<const N: usize>(&mut self) -> Result<[Real; N], PacketError> {
        let mut values = [Real::default(); N];
        for value in values.iter_mut() {
            *value = self.read_real()?;
        }
        Ok(values)
    }

    fn finish(self) -> Result<(), PacketError> {
        if self.position == self.bytes.len() {
            Ok(())
        } else {
            Err(PacketError::WrongLength {
                expected: self.bytes.len() - self.position,
                actual: self.bytes.len(),
            })
        }
    }
}

/// Encodes a packet into the bounded, checksummed wire format.
pub fn encode_packet(packet: &AuthorityPacket) -> Vec<u8> {
    let mut writer = PacketWriter::new();
    writer.bytes.extend_from_slice(WIRE_MAGIC);
    writer.write_u8(WIRE_VERSION);
    writer.write_u64(packet.sequence);
    writer.write_u64(packet.ack_tick);
    writer.write_u64(packet.server_tick);
    writer.write_u32(packet.state.entity_id);
    writer.write_u64(packet.state.tick);
    writer.write_u64(packet.state.collision_epoch);
    writer.write_real_array(packet.state.position);
    writer.write_real_array(packet.state.rotation);
    writer.write_real_array(packet.state.linear_velocity);
    writer.write_real_array(packet.state.angular_velocity);
    let flags = u8::from(packet.state.grounded) | (u8::from(packet.state.sleeping) << 1);
    writer.write_u8(flags);
    writer.finish()
}

/// Decodes and authenticates a packet. Malformed bytes return an error that the
/// caller can count and ignore without touching physics state.
pub fn decode_packet(bytes: &[u8]) -> Result<AuthorityPacket, PacketError> {
    if bytes.len() < WIRE_MAGIC.len() + 1 + CHECKSUM_LEN {
        return Err(PacketError::Truncated);
    }
    if &bytes[..WIRE_MAGIC.len()] != WIRE_MAGIC {
        return Err(PacketError::BadMagic);
    }
    if bytes[WIRE_MAGIC.len()] != WIRE_VERSION {
        return Err(PacketError::UnsupportedVersion(bytes[WIRE_MAGIC.len()]));
    }

    let payload_len = bytes.len() - CHECKSUM_LEN;
    let checksum_bytes: [u8; CHECKSUM_LEN] = bytes[payload_len..]
        .try_into()
        .expect("checksum length checked");
    let expected_checksum = u64::from_le_bytes(checksum_bytes);
    let actual_checksum = fnv1a(&bytes[..payload_len]);
    if expected_checksum != actual_checksum {
        return Err(PacketError::BadChecksum {
            expected: expected_checksum,
            actual: actual_checksum,
        });
    }

    let mut reader = PacketReader::new(&bytes[WIRE_MAGIC.len() + 1..payload_len]);
    let sequence = reader.read_u64()?;
    let ack_tick = reader.read_u64()?;
    let server_tick = reader.read_u64()?;
    let entity_id = reader.read_u32()?;
    let tick = reader.read_u64()?;
    let collision_epoch = reader.read_u64()?;
    let position = reader.read_real_array::<3>()?;
    let rotation = reader.read_real_array::<4>()?;
    let linear_velocity = reader.read_real_array::<3>()?;
    let angular_velocity = reader.read_real_array::<3>()?;
    let flags = reader.read_u8()?;
    reader.finish()?;

    Ok(AuthorityPacket {
        sequence,
        ack_tick,
        server_tick,
        state: ActorSnapshot {
            entity_id,
            tick,
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            grounded: flags & 1 == 1,
            sleeping: flags & 2 == 2,
            collision_epoch,
        },
    })
}

#[cfg(feature = "std")]
pub mod threading {
    //! Thread-safe ingress boundary between network threads and the sim thread.

    use super::{AuthorityPacket, decode_packet};
    use alloc::collections::VecDeque;
    use alloc::vec::Vec;
    use std::sync::{Arc, Mutex};

    /// Bounded raw-byte inbox. Decoding happens on the simulation thread.
    #[derive(Debug)]
    pub struct PacketInbox {
        raw: VecDeque<Vec<u8>>,
        capacity: usize,
        pushed: u64,
        dropped_oldest: u64,
        invalid_bytes: u64,
    }

    impl PacketInbox {
        /// Creates an inbox with the supplied maximum queued packet count.
        pub fn new(capacity: usize) -> Self {
            Self {
                raw: VecDeque::with_capacity(capacity.min(1024)),
                capacity: capacity.max(1),
                pushed: 0,
                dropped_oldest: 0,
                invalid_bytes: 0,
            }
        }

        /// Queues one raw packet. When full, the oldest unprocessed packet is
        /// dropped so a burst cannot grow memory without bound.
        pub fn push_raw(&mut self, bytes: Vec<u8>) {
            self.pushed = self.pushed.wrapping_add(1);
            if self.raw.len() >= self.capacity {
                self.raw.pop_front();
                self.dropped_oldest = self.dropped_oldest.wrapping_add(1);
            }
            self.raw.push_back(bytes);
        }

        /// Current queued packet count.
        pub fn len(&self) -> usize {
            self.raw.len()
        }

        /// Returns `true` when the inbox contains no packets.
        pub fn is_empty(&self) -> bool {
            self.raw.is_empty()
        }

        /// Total raw packets ever pushed.
        pub fn pushed_count(&self) -> u64 {
            self.pushed
        }

        /// Total oldest packets evicted by capacity pressure.
        pub fn dropped_count(&self) -> u64 {
            self.dropped_oldest
        }

        /// Drains and decodes all queued packets, counting malformed bytes.
        pub fn drain_decoded(&mut self) -> PacketDrain {
            let mut packets = Vec::new();
            let mut invalid_now = 0u64;
            while let Some(bytes) = self.raw.pop_front() {
                match decode_packet(&bytes) {
                    Ok(packet) => packets.push(packet),
                    Err(_) => invalid_now = invalid_now.wrapping_add(1),
                }
            }
            self.invalid_bytes = self.invalid_bytes.wrapping_add(invalid_now);
            PacketDrain {
                packets,
                invalid_now,
                invalid_total: self.invalid_bytes,
                dropped_total: self.dropped_oldest,
                pushed_total: self.pushed,
            }
        }
    }

    /// Result of draining a [`PacketInbox`].
    #[derive(Clone, Debug)]
    pub struct PacketDrain {
        /// Successfully decoded packets, in queue order.
        pub packets: Vec<AuthorityPacket>,
        /// Malformed packets in this drain.
        pub invalid_now: u64,
        /// Cumulative malformed packet count.
        pub invalid_total: u64,
        /// Cumulative capacity evictions.
        pub dropped_total: u64,
        /// Cumulative pushed packet count.
        pub pushed_total: u64,
    }

    /// `Send + Sync` handle shared by network producer threads.
    #[derive(Clone, Debug)]
    pub struct SharedPacketInbox {
        inner: Arc<Mutex<PacketInbox>>,
    }

    impl SharedPacketInbox {
        /// Creates a shared bounded inbox.
        pub fn new(capacity: usize) -> Self {
            Self {
                inner: Arc::new(Mutex::new(PacketInbox::new(capacity))),
            }
        }

        /// Pushes raw bytes from any network thread.
        pub fn push_raw(&self, bytes: Vec<u8>) {
            let mut inbox = self
                .inner
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            inbox.push_raw(bytes);
        }

        /// Drains and decodes all queued packets on the simulation thread.
        pub fn drain_decoded(&self) -> PacketDrain {
            let mut inbox = self
                .inner
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            inbox.drain_decoded()
        }

        /// Returns the current queue length.
        pub fn len(&self) -> usize {
            self.inner
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .len()
        }

        /// Returns `true` if the shared inbox is empty.
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Default)]
    struct FakeBackend {
        x: Real,
        restored: Vec<ActorSnapshot>,
        steps: HashMap<u64, PlayerInput>,
    }

    impl RollbackBackend for FakeBackend {
        fn restore_actor(&mut self, state: &ActorSnapshot) {
            self.x = state.position[0];
            self.restored.push(*state);
        }

        fn step_input(&mut self, input: &PlayerInput, next_tick: u64) -> ActorSnapshot {
            self.steps.insert(next_tick, *input);
            self.x = next_tick as Real * (1.0 / 60.0) * input.axis_x;
            ActorSnapshot {
                entity_id: 1,
                tick: next_tick,
                position: [self.x, 0.5, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                linear_velocity: [input.axis_x * 1.0, 0.0, 0.0],
                angular_velocity: [0.0; 3],
                grounded: true,
                sleeping: false,
                collision_epoch: 1,
            }
        }
    }

    fn packet(sequence: u64, tick: u64, x: Real) -> AuthorityPacket {
        let mut state = ActorSnapshot::neutral(1, tick, 1);
        state.position[0] = x;
        state.linear_velocity[0] = 1.0;
        AuthorityPacket {
            sequence,
            ack_tick: tick.saturating_sub(1),
            server_tick: tick,
            state,
        }
    }

    fn seed_history(coordinator: &mut RollbackCoordinator, ticks: core::ops::RangeInclusive<u64>) {
        let mut backend = FakeBackend::default();
        for tick in ticks {
            let input = PlayerInput::forward_x();
            let state = if tick == 0 {
                ActorSnapshot::neutral(1, 0, 1)
            } else {
                backend.step_input(&input, tick)
            };
            coordinator
                .record_frame(PredictionFrame { tick, state, input })
                .unwrap();
        }
    }

    #[test]
    fn codec_round_trips_valid_packet() {
        let packet = packet(7, 12, 3.5);
        let bytes = encode_packet(&packet);
        let decoded = decode_packet(&bytes).expect("decode");
        assert_eq!(decoded, packet);
    }

    #[test]
    fn malformed_packets_are_rejected() {
        let valid = encode_packet(&packet(1, 1, 0.0));
        assert!(matches!(
            decode_packet(&[0u8; 8]),
            Err(PacketError::Truncated)
        ));

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_packet(&bad_magic),
            Err(PacketError::BadMagic)
        ));

        let mut bad_version = valid.clone();
        bad_version[WIRE_MAGIC.len()] = 99;
        assert!(matches!(
            decode_packet(&bad_version),
            Err(PacketError::UnsupportedVersion(99))
        ));

        let mut bad_checksum = valid.clone();
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0xff;
        assert!(matches!(
            decode_packet(&bad_checksum),
            Err(PacketError::BadChecksum { .. })
        ));

        let mut nan_packet = packet(2, 2, 0.0);
        nan_packet.state.position[0] = Real::NAN;
        let bytes = encode_packet(&nan_packet);
        let decoded = decode_packet(&bytes).expect("checksummed nan still decodes");
        let mut coordinator = RollbackCoordinator::new(RollbackConfig::default());
        seed_history(&mut coordinator, 0..=10);
        let mut backend = FakeBackend::default();
        let outcome = coordinator.process_packet(decoded, &mut backend);
        assert!(matches!(
            outcome,
            RollbackOutcome::Ignored {
                reason: RejectReason::InvalidState(StateValidation::NonFinite)
            }
        ));
        assert!(backend.restored.is_empty());
    }

    #[test]
    fn rollback_restores_target_and_replays_bounded_inputs() {
        let mut config = RollbackConfig::default();
        config.history_capacity = 32;
        config.max_replay_steps = 8;
        let mut coordinator = RollbackCoordinator::new(config);
        seed_history(&mut coordinator, 0..=10);

        let corrected = packet(100, 4, -1.25);
        let mut backend = FakeBackend::default();
        let outcome = coordinator.process_packet(corrected, &mut backend);
        let report = match outcome {
            RollbackOutcome::Applied(report) => report,
            RollbackOutcome::Ignored { reason } => panic!("rollback rejected: {reason:?}"),
        };

        assert_eq!(report.target_tick, 4);
        assert_eq!(report.current_tick, 10);
        assert_eq!(report.replay_steps, 6);
        assert_eq!(backend.restored.len(), 1);
        assert_eq!(backend.restored[0].position[0], -1.25);
        for tick in 5..=10 {
            assert!(
                backend.steps.contains_key(&tick),
                "missing replay tick {tick}"
            );
        }

        let target = coordinator.frame_at(4).expect("target retained");
        assert_eq!(target.state.position[0], -1.25);
        let replayed = coordinator.frame_at(10).expect("latest retained");
        assert_eq!(replayed.state.tick, 10);
        assert_eq!(coordinator.metrics().rollbacks_applied, 1);
        assert_eq!(coordinator.metrics().replay_steps_total, 6);
    }

    #[test]
    fn stale_and_too_large_rollbacks_are_ignored_without_backend_use() {
        let mut config = RollbackConfig::default();
        config.history_capacity = 8;
        config.max_replay_steps = 3;
        let mut coordinator = RollbackCoordinator::new(config);
        seed_history(&mut coordinator, 0..=20);
        assert_eq!(coordinator.history_len(), 8);
        assert_eq!(coordinator.oldest_tick(), Some(13));

        let mut backend = FakeBackend::default();
        let old = packet(1, 5, 0.0);
        let outcome = coordinator.process_packet(old, &mut backend);
        assert!(matches!(
            outcome,
            RollbackOutcome::Ignored {
                reason: RejectReason::StaleHistory { target: 5, .. }
            }
        ));
        assert!(backend.restored.is_empty());

        let too_large = packet(2, 16, coordinator.frame_at(16).unwrap().state.position[0]);
        let outcome = coordinator.process_packet(too_large, &mut backend);
        assert!(matches!(
            outcome,
            RollbackOutcome::Ignored {
                reason: RejectReason::ReplayTooLarge { steps: 4, limit: 3 }
            }
        ));
        assert!(backend.restored.is_empty());
    }

    #[test]
    fn duplicate_and_stale_sequences_do_not_rollback_twice() {
        let mut coordinator = RollbackCoordinator::new(RollbackConfig::default());
        seed_history(&mut coordinator, 0..=10);
        let authority = packet(42, 8, coordinator.frame_at(8).unwrap().state.position[0]);
        let mut backend = FakeBackend::default();

        let first = coordinator.process_packet(authority, &mut backend);
        assert!(first.applied());
        let second = coordinator.process_packet(authority, &mut backend);
        assert!(matches!(
            second,
            RollbackOutcome::Ignored {
                reason: RejectReason::DuplicateSequence(42)
            }
        ));
        let older = packet(41, 9, coordinator.frame_at(9).unwrap().state.position[0]);
        let third = coordinator.process_packet(older, &mut backend);
        assert!(matches!(
            third,
            RollbackOutcome::Ignored {
                reason: RejectReason::StaleSequence {
                    sequence: 41,
                    last: 42
                }
            }
        ));
        assert_eq!(backend.restored.len(), 1);
        assert_eq!(coordinator.metrics().duplicate_packets, 2);
    }

    #[test]
    fn collision_epoch_and_impossible_teleport_are_rejected() {
        let mut coordinator = RollbackCoordinator::new(RollbackConfig::default());
        seed_history(&mut coordinator, 0..=10);
        let mut backend = FakeBackend::default();

        let mut wrong_epoch = packet(1, 8, 0.0);
        wrong_epoch.state.collision_epoch = 99;
        assert!(matches!(
            coordinator.process_packet(wrong_epoch, &mut backend),
            RollbackOutcome::Ignored {
                reason: RejectReason::CollisionEpochMismatch { .. }
            }
        ));

        let mut teleport = packet(2, 8, 1_000.0);
        teleport.state.collision_epoch = 1;
        assert!(matches!(
            coordinator.process_packet(teleport, &mut backend),
            RollbackOutcome::Ignored {
                reason: RejectReason::ImpossibleCorrection { .. }
            }
        ));
        assert!(backend.restored.is_empty());
    }

    #[test]
    fn two_hour_session_keeps_ring_and_counters_bounded() {
        let mut config = RollbackConfig::default();
        config.history_capacity = 64;
        config.max_replay_steps = 16;
        let mut coordinator = RollbackCoordinator::new(config);
        let mut backend = FakeBackend::default();
        let steps = 60 * 60 * 2 * 60;

        coordinator
            .record_frame(PredictionFrame {
                tick: 0,
                state: ActorSnapshot::neutral(1, 0, 1),
                input: PlayerInput::NEUTRAL,
            })
            .unwrap();

        for tick in 1..=steps {
            let input = PlayerInput::forward_x();
            let state = backend.step_input(&input, tick);
            coordinator
                .record_frame(PredictionFrame { tick, state, input })
                .unwrap();

            if tick % 60 == 0 && tick >= 10 {
                let target = tick - 6;
                let target_state = coordinator.frame_at(target).unwrap().state;
                let correction = packet((tick / 60) as u64, target, target_state.position[0]);
                let outcome = coordinator.process_packet(correction, &mut backend);
                assert!(outcome.applied(), "tick {tick}: {outcome:?}");
            }
        }

        assert_eq!(coordinator.history_len(), 64);
        assert_eq!(coordinator.oldest_tick(), Some(steps - 63));
        assert_eq!(coordinator.newest_tick(), Some(steps));
        assert_eq!(coordinator.metrics().rollbacks_applied, 7_200);
        assert_eq!(coordinator.metrics().replay_steps_total, 7_200 * 6);
        assert_eq!(coordinator.metrics().packets_ignored, 0);
        assert!(
            coordinator.estimated_history_bytes()
                < 64 * core::mem::size_of::<PredictionFrame>() + 1
        );
    }

    #[test]
    fn timing_metric_flags_budget_violation() {
        let mut coordinator = RollbackCoordinator::new(RollbackConfig::default());
        coordinator.record_rollback_ns(ROLLBACK_FRAME_BUDGET_NS);
        assert_eq!(coordinator.metrics().budget_violations, 0);
        coordinator.record_rollback_ns(ROLLBACK_FRAME_BUDGET_NS + 1);
        assert_eq!(coordinator.metrics().budget_violations, 1);
        assert_eq!(
            coordinator.metrics().max_rollback_ns,
            ROLLBACK_FRAME_BUDGET_NS + 1
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn shared_inbox_decodes_concurrent_producers_without_race() {
        let inbox = threading::SharedPacketInbox::new(4_096);
        let mut handles = Vec::new();
        for producer in 0..8u64 {
            let inbox = inbox.clone();
            handles.push(std::thread::spawn(move || {
                for index in 0..250u64 {
                    let sequence = producer * 1_000 + index;
                    let tick = 64 + (sequence % 48);
                    let valid = packet(sequence + 1, tick, (tick as Real) / 60.0);
                    inbox.push_raw(encode_packet(&valid));
                    if index % 7 == 0 {
                        inbox.push_raw(alloc::vec![0u8; 11]);
                    }
                    if index % 11 == 0 {
                        let mut corrupt = encode_packet(&packet(sequence + 10_000, tick, 0.0));
                        *corrupt.last_mut().unwrap() ^= 0x5a;
                        inbox.push_raw(corrupt);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("producer thread");
        }

        let drain = inbox.drain_decoded();
        assert!(drain.packets.len() > 1_500);
        assert!(drain.invalid_now > 0);
        assert!(inbox.is_empty());
        let second = inbox.drain_decoded();
        assert!(second.packets.is_empty());
        assert_eq!(second.invalid_now, 0);
    }
}
