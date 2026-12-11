//! End-to-end verification for prediction + rollback reconciliation.
//!
//! These tests drive a real `rapier3d::PhysicsWorld` with a dynamic ball and a
//! thin wall. The coordinator restores the complete `ActorSnapshot` (pose,
//! velocities, sleep/epoch state), replays recorded inputs through Rapier, and
//! the result is compared against an independent reference world.

use rapier3d::network_rollback::*;
use rapier3d::prelude::*;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const DT: f32 = 1.0 / 60.0;
const PLAYER_RADIUS: f32 = 0.5;
const MOVE_SPEED: f32 = 10.0;
const ENTITY_ID: u32 = 82174;
const COLLISION_EPOCH: u64 = 1;
const WALL_CENTER_X: f32 = 0.0;
const WALL_HALF_X: f32 = 0.25;
const WALL_LEFT_FACE_X: f32 = WALL_CENTER_X - WALL_HALF_X;
const START_X: f32 = -2.6;

fn make_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = DT;

    world.insert(
        RigidBodyBuilder::fixed()
            .translation(Vector::new(0.0, -0.5, 0.0))
            .build(),
        ColliderBuilder::cuboid(12.0, 0.5, 6.0)
            .friction(0.0)
            .restitution(0.0),
    );

    world.insert(
        RigidBodyBuilder::fixed()
            .translation(Vector::new(WALL_CENTER_X, 2.0, 0.0))
            .build(),
        ColliderBuilder::cuboid(WALL_HALF_X, 2.0, 6.0)
            .friction(0.0)
            .restitution(0.0),
    );

    world
}

fn insert_player(world: &mut PhysicsWorld, x: f32) -> (RigidBodyHandle, ColliderHandle) {
    world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(x, PLAYER_RADIUS, 0.0))
            .ccd_enabled(true)
            .can_sleep(false),
        ColliderBuilder::ball(PLAYER_RADIUS)
            .friction(0.0)
            .restitution(0.0),
    )
}

fn player_snapshot(
    world: &PhysicsWorld,
    body: RigidBodyHandle,
    collider: ColliderHandle,
    tick: u64,
) -> ActorSnapshot {
    let rigid_body = &world.bodies[body];
    let position = rigid_body.translation();
    let rotation = rigid_body.rotation();
    let linear_velocity = rigid_body.linvel();
    let angular_velocity = rigid_body.angvel();
    let grounded = world.contact_pairs_with(collider).any(|pair| {
        pair.manifolds()
            .iter()
            .any(|manifold| !manifold.contacts().is_empty())
    });

    ActorSnapshot {
        entity_id: ENTITY_ID,
        tick,
        position: [position.x, position.y, position.z],
        rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
        linear_velocity: [linear_velocity.x, linear_velocity.y, linear_velocity.z],
        angular_velocity: [angular_velocity.x, angular_velocity.y, angular_velocity.z],
        grounded,
        sleeping: rigid_body.is_sleeping(),
        collision_epoch: COLLISION_EPOCH,
    }
}

fn restore_player(world: &mut PhysicsWorld, body: RigidBodyHandle, state: &ActorSnapshot) {
    let pose = Pose::from_parts(
        Vector::new(state.position[0], state.position[1], state.position[2]),
        Rotation::from_xyzw(
            state.rotation[0],
            state.rotation[1],
            state.rotation[2],
            state.rotation[3],
        ),
    );
    let rigid_body = &mut world.bodies[body];
    rigid_body.set_position(pose, true);
    rigid_body.set_linvel(
        Vector::new(
            state.linear_velocity[0],
            state.linear_velocity[1],
            state.linear_velocity[2],
        ),
        true,
    );
    rigid_body.set_angvel(
        Vector::new(
            state.angular_velocity[0],
            state.angular_velocity[1],
            state.angular_velocity[2],
        ),
        true,
    );
    if state.sleeping {
        rigid_body.sleep();
    } else {
        rigid_body.wake_up(true);
    }
}

struct RapierRollbackBackend<'a> {
    world: &'a mut PhysicsWorld,
    body: RigidBodyHandle,
    collider: ColliderHandle,
}

impl<'a> RapierRollbackBackend<'a> {
    fn new(world: &'a mut PhysicsWorld, body: RigidBodyHandle, collider: ColliderHandle) -> Self {
        Self {
            world,
            body,
            collider,
        }
    }

    fn snapshot(&self, tick: u64) -> ActorSnapshot {
        player_snapshot(&*self.world, self.body, self.collider, tick)
    }

    fn translation(&self) -> [f32; 3] {
        let position = self.world.bodies[self.body].translation();
        [position.x, position.y, position.z]
    }
}

impl RollbackBackend for RapierRollbackBackend<'_> {
    fn restore_actor(&mut self, state: &ActorSnapshot) {
        restore_player(self.world, self.body, state);
    }

    fn step_input(&mut self, input: &PlayerInput, next_tick: u64) -> ActorSnapshot {
        let vertical_velocity = self.world.bodies[self.body].linvel().y;
        let horizontal_x = input.axis_x * MOVE_SPEED;
        let horizontal_z = input.axis_z * MOVE_SPEED;
        self.world.bodies[self.body].set_linvel(
            Vector::new(horizontal_x, vertical_velocity, horizontal_z),
            true,
        );
        if input.jump {
            self.world.bodies[self.body]
                .set_linvel(Vector::new(horizontal_x, 6.0, horizontal_z), true);
        }
        self.world.step();
        player_snapshot(self.world, self.body, self.collider, next_tick)
    }
}

fn test_config() -> RollbackConfig {
    RollbackConfig {
        history_capacity: 256,
        max_replay_steps: 64,
        packet_capacity: 4_096,
        entity_id: ENTITY_ID,
        collision_epoch: COLLISION_EPOCH,
        max_correction_distance: 16.0,
        ..RollbackConfig::default()
    }
}

fn assert_snapshots_close(actual: &ActorSnapshot, expected: &ActorSnapshot, tolerance: f32) {
    let check = |name: &str, actual: f32, expected: f32| {
        let error = (actual - expected).abs();
        assert!(
            error <= tolerance,
            "{name} mismatch: actual={actual:?}, expected={expected:?}, error={error}"
        );
    };
    for index in 0..3 {
        check(
            &format!("position[{index}]"),
            actual.position[index],
            expected.position[index],
        );
        check(
            &format!("linear_velocity[{index}]"),
            actual.linear_velocity[index],
            expected.linear_velocity[index],
        );
        check(
            &format!("angular_velocity[{index}]"),
            actual.angular_velocity[index],
            expected.angular_velocity[index],
        );
    }
    for index in 0..4 {
        check(
            &format!("rotation[{index}]"),
            actual.rotation[index],
            expected.rotation[index],
        );
    }
    assert_eq!(actual.tick, expected.tick);
}

fn write_optional_report(name: &str, report: serde_json::Value) {
    if std::env::var("NETWORK_ROLLBACK_REPORT").is_err() {
        return;
    }
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/verify");
    fs::create_dir_all(&directory).expect("create verification directory");
    let path = directory.join(name);
    fs::write(
        &path,
        serde_json::to_vec_pretty(&report).expect("encode report"),
    )
    .expect("write verification report");
    println!("network rollback report written to {}", path.display());
}

fn percentile_ns(samples: &[u64], quantile: f64) -> Option<u64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let rank = ((sorted.len() as f64 * quantile).ceil() as usize).clamp(1, sorted.len());
    Some(sorted[rank - 1])
}

#[test]
fn rollback_restores_full_physics_state_and_matches_reference_replay() {
    let mut live_world = make_world();
    let (live_body, live_collider) = insert_player(&mut live_world, START_X);
    let mut coordinator = RollbackCoordinator::new(test_config());
    let mut live_backend = RapierRollbackBackend::new(&mut live_world, live_body, live_collider);

    let initial = live_backend.snapshot(0);
    coordinator
        .record_frame(PredictionFrame {
            tick: 0,
            state: initial,
            input: PlayerInput::NEUTRAL,
        })
        .unwrap();

    const PREDICTED_TICK: u64 = 30;
    for tick in 1..=PREDICTED_TICK {
        let state = live_backend.step_input(&PlayerInput::forward_x(), tick);
        coordinator
            .record_frame(PredictionFrame {
                tick,
                state,
                input: PlayerInput::forward_x(),
            })
            .unwrap();
    }

    // The server has a slightly slower authoritative simulation through tick 24.
    let mut server_world = make_world();
    let (server_body, server_collider) = insert_player(&mut server_world, START_X);
    let mut server_backend =
        RapierRollbackBackend::new(&mut server_world, server_body, server_collider);
    for tick in 1..=24 {
        let mut slow_input = PlayerInput::forward_x();
        slow_input.axis_x = 0.55;
        server_backend.step_input(&slow_input, tick);
    }
    let mut authoritative_state = server_backend.snapshot(24);
    authoritative_state.entity_id = ENTITY_ID;
    authoritative_state.collision_epoch = COLLISION_EPOCH;
    let packet = AuthorityPacket {
        sequence: 1,
        ack_tick: 23,
        server_tick: 24,
        state: authoritative_state,
    };
    let packet_bytes = encode_packet(&packet);

    let rollback_started = Instant::now();
    let outcome = coordinator.process_raw(&packet_bytes, &mut live_backend);
    let rollback_ns = rollback_started.elapsed().as_nanos() as u64;
    coordinator.record_rollback_ns(rollback_ns);
    let report = match outcome {
        RollbackOutcome::Applied(report) => report,
        RollbackOutcome::Ignored { reason } => {
            panic!("valid correction was ignored: {reason:?}")
        }
    };
    assert_eq!(report.target_tick, 24);
    assert_eq!(report.current_tick, PREDICTED_TICK);
    assert_eq!(report.replay_steps, 6);

    // Independent reference: restore the same authoritative state and replay the
    // same recorded inputs in a fresh identical Rapier world.
    let mut reference_world = make_world();
    let (reference_body, reference_collider) = insert_player(&mut reference_world, START_X);
    let mut reference_backend =
        RapierRollbackBackend::new(&mut reference_world, reference_body, reference_collider);
    reference_backend.restore_actor(&authoritative_state);
    let mut reference_states = Vec::new();
    for tick in 25..=PREDICTED_TICK {
        let input = coordinator
            .frame_at(tick)
            .expect("replayed frame retained")
            .input;
        reference_states.push(reference_backend.step_input(&input, tick));
    }

    let live_final = live_backend.snapshot(PREDICTED_TICK);
    let reference_final = reference_states.last().expect("reference final state");
    assert_snapshots_close(&live_final, reference_final, 2.0e-3);

    for (offset, tick) in (25..=PREDICTED_TICK).enumerate() {
        let reconciled = coordinator.frame_at(tick).expect("history updated").state;
        assert_snapshots_close(&reconciled, &reference_states[offset], 2.0e-3);
    }

    // The corrected/replayed character must remain on the near side of the wall.
    let right_edge = live_final.position[0] + PLAYER_RADIUS;
    assert!(
        live_final.position[1] > 0.38 && live_final.position[1] < 0.64,
        "player lost ground contact: y={}",
        live_final.position[1]
    );
    assert!(
        right_edge <= WALL_LEFT_FACE_X + 0.025,
        "rollback replay clipped wall: center_x={}, right_edge={right_edge}, wall_left={WALL_LEFT_FACE_X}",
        live_final.position[0]
    );
    assert!(
        live_final.position[0] > -1.25,
        "rollback moved character unexpectedly far left: {}",
        live_final.position[0]
    );

    let has_contact = live_world
        .contact_pairs_with(live_collider)
        .any(|pair| !pair.manifolds().is_empty());
    assert!(
        has_contact,
        "real Rapier contact manifold missing after rollback"
    );
    assert!(live_world.quarantine().is_empty());
    assert_eq!(coordinator.metrics().budget_violations, 0);

    write_optional_report(
        "network-rollback-consistency.json",
        json!({
            "scenario": "full_state_rollback_reference_replay",
            "target_tick": 24,
            "current_tick": PREDICTED_TICK,
            "replay_steps": report.replay_steps,
            "rollback_ns": rollback_ns,
            "rollback_ms": rollback_ns as f64 / 1_000_000.0,
            "budget_ms": 2.0,
            "budget_passed": rollback_ns <= ROLLBACK_FRAME_BUDGET_NS,
            "max_state_error_tolerance": 0.002,
            "final_position": [
                live_final.position[0],
                live_final.position[1],
                live_final.position[2]
            ],
            "reference_position": [
                reference_final.position[0],
                reference_final.position[1],
                reference_final.position[2]
            ],
            "right_edge": right_edge,
            "wall_left_face_x": WALL_LEFT_FACE_X,
            "contact_manifold_present": has_contact,
            "quarantine_empty": live_world.quarantine().is_empty(),
        }),
    );
}

#[test]
fn concurrent_network_ingress_and_frame_rollbacks_have_no_race() {
    let mut world = make_world();
    let (body, collider) = insert_player(&mut world, -6.0);
    let mut coordinator = RollbackCoordinator::new(test_config());
    let mut backend = RapierRollbackBackend::new(&mut world, body, collider);

    coordinator
        .record_frame(PredictionFrame {
            tick: 0,
            state: backend.snapshot(0),
            input: PlayerInput::NEUTRAL,
        })
        .unwrap();

    let inbox = Arc::new(threading::SharedPacketInbox::new(4_096));
    let sequence = Arc::new(AtomicU64::new(1_000));
    let mut producers = Vec::new();

    for producer in 0..6u64 {
        let inbox = Arc::clone(&inbox);
        let sequence = Arc::clone(&sequence);
        producers.push(thread::spawn(move || {
            for index in 0..240u64 {
                let packet_sequence = sequence.fetch_add(1, Ordering::Relaxed);
                if index % 3 == 0 {
                    inbox.push_raw(vec![0x7f; 17]);
                } else {
                    let tick = ((producer * 31 + index * 7) % 180) + 1;
                    let mut state = ActorSnapshot::neutral(ENTITY_ID, tick, COLLISION_EPOCH + 1);
                    state.position[0] = -6.0 + tick as f32 * 0.05;
                    let packet = AuthorityPacket {
                        sequence: packet_sequence,
                        ack_tick: tick - 1,
                        server_tick: tick,
                        state,
                    };
                    inbox.push_raw(encode_packet(&packet));
                }
                if index % 5 == 0 {
                    thread::sleep(Duration::from_micros(40));
                }
            }
        }));
    }

    let mut decoded_packets = 0u64;
    let mut malformed_packets = 0u64;
    let mut applied_rollbacks = 0usize;
    let mut ignored_packets = 0usize;

    for frame in 0..180u64 {
        let drain = inbox.drain_decoded();
        decoded_packets += drain.packets.len() as u64;
        malformed_packets += drain.invalid_now;
        for packet in drain.packets {
            match coordinator.process_packet(packet, &mut backend) {
                RollbackOutcome::Applied(_) => applied_rollbacks += 1,
                RollbackOutcome::Ignored { .. } => ignored_packets += 1,
            }
        }

        let state = backend.step_input(&PlayerInput::forward_x(), frame + 1);
        coordinator
            .record_frame(PredictionFrame {
                tick: frame + 1,
                state,
                input: PlayerInput::forward_x(),
            })
            .unwrap();

        if (frame + 1) % 30 == 0 {
            let current_tick = coordinator.current_tick();
            let target_tick = current_tick - 6;
            let target_state = coordinator.frame_at(target_tick).unwrap().state;
            let correction = AuthorityPacket {
                sequence: 20_000 + frame,
                ack_tick: target_tick,
                server_tick: target_tick,
                state: target_state,
            };
            match coordinator.process_packet(correction, &mut backend) {
                RollbackOutcome::Applied(report) => {
                    assert_eq!(report.replay_steps, 6);
                    applied_rollbacks += 1;
                }
                RollbackOutcome::Ignored { reason } => {
                    panic!("scheduled rollback ignored: {reason:?}")
                }
            }
        }
    }

    for producer in producers {
        producer.join().expect("network producer thread panicked");
    }

    let final_drain = inbox.drain_decoded();
    decoded_packets += final_drain.packets.len() as u64;
    malformed_packets += final_drain.invalid_now;
    for packet in final_drain.packets {
        match coordinator.process_packet(packet, &mut backend) {
            RollbackOutcome::Applied(_) => applied_rollbacks += 1,
            RollbackOutcome::Ignored { .. } => ignored_packets += 1,
        }
    }

    let final_position = backend.translation();
    assert!(inbox.is_empty());
    assert!(
        malformed_packets > 0,
        "malformed producer packets should be observed"
    );
    assert!(coordinator.metrics().epoch_mismatches > 0);
    assert!(
        applied_rollbacks >= 6,
        "expected scheduled rollbacks plus any valid drains"
    );
    assert!(ignored_packets > 0);
    assert!(coordinator.history_len() <= test_config().history_capacity);
    assert!(world.quarantine().is_empty());

    assert!(
        final_position[0].is_finite()
            && final_position[1].is_finite()
            && final_position[2].is_finite()
    );

    write_optional_report(
        "network-rollback-concurrency.json",
        json!({
            "scenario": "concurrent_inbox_and_prediction_rollback",
            "producer_threads": 6,
            "frames": 180,
            "decoded_packets": decoded_packets,
            "malformed_packets": malformed_packets,
            "applied_rollbacks": applied_rollbacks,
            "ignored_packets": ignored_packets,
            "epoch_mismatches": coordinator.metrics().epoch_mismatches,
            "history_len": coordinator.history_len(),
            "history_capacity": test_config().history_capacity,
            "quarantine_empty": world.quarantine().is_empty(),
            "final_position": [
                final_position[0],
                final_position[1],
                final_position[2]
            ],
        }),
    );
}

#[test]
fn anomalous_packets_are_ignored_without_changing_rapier_state() {
    let mut world = make_world();
    let (body, collider) = insert_player(&mut world, -1.0);
    let mut coordinator = RollbackCoordinator::new(test_config());
    let mut backend = RapierRollbackBackend::new(&mut world, body, collider);

    coordinator
        .record_frame(PredictionFrame {
            tick: 0,
            state: backend.snapshot(0),
            input: PlayerInput::NEUTRAL,
        })
        .unwrap();
    for tick in 1..=20u64 {
        let state = backend.step_input(&PlayerInput::forward_x(), tick);
        coordinator
            .record_frame(PredictionFrame {
                tick,
                state,
                input: PlayerInput::forward_x(),
            })
            .unwrap();
    }

    let before = backend.snapshot(20);
    let malformed_bytes = [vec![0u8; 8], {
        let mut bytes = encode_packet(&AuthorityPacket {
            sequence: 1,
            ack_tick: 19,
            server_tick: 18,
            state: coordinator.frame_at(18).unwrap().state,
        });
        bytes[0] ^= 0xff;
        bytes
    }];
    for bytes in &malformed_bytes {
        let outcome = coordinator.process_raw(bytes, &mut backend);
        assert!(!outcome.applied(), "malformed packet applied: {outcome:?}");
        let after = backend.snapshot(20);
        assert_eq!(before, after);
    }

    let mut nan_state = coordinator.frame_at(18).unwrap().state;
    nan_state.position[0] = f32::NAN;
    let nan_packet = AuthorityPacket {
        sequence: 2,
        ack_tick: 17,
        server_tick: 18,
        state: nan_state,
    };
    assert!(
        !coordinator
            .process_packet(nan_packet, &mut backend)
            .applied()
    );

    let mut teleport_state = coordinator.frame_at(18).unwrap().state;
    teleport_state.position[0] = 500.0;
    let teleport_packet = AuthorityPacket {
        sequence: 3,
        ack_tick: 17,
        server_tick: 18,
        state: teleport_state,
    };
    assert!(
        !coordinator
            .process_packet(teleport_packet, &mut backend)
            .applied()
    );

    let mut wrong_epoch_state = coordinator.frame_at(18).unwrap().state;
    wrong_epoch_state.collision_epoch = COLLISION_EPOCH + 7;
    let wrong_epoch_packet = AuthorityPacket {
        sequence: 4,
        ack_tick: 17,
        server_tick: 18,
        state: wrong_epoch_state,
    };
    assert!(
        !coordinator
            .process_packet(wrong_epoch_packet, &mut backend)
            .applied()
    );

    let future_packet = AuthorityPacket {
        sequence: 5,
        ack_tick: 20,
        server_tick: 100,
        state: ActorSnapshot::neutral(ENTITY_ID, 100, COLLISION_EPOCH),
    };
    assert!(
        !coordinator
            .process_packet(future_packet, &mut backend)
            .applied()
    );

    // A valid packet applies once; its exact duplicate is ignored.
    let valid_state = coordinator.frame_at(18).unwrap().state;
    let valid_packet = AuthorityPacket {
        sequence: 100,
        ack_tick: 17,
        server_tick: 18,
        state: valid_state,
    };
    assert!(
        coordinator
            .process_packet(valid_packet, &mut backend)
            .applied()
    );
    let after_valid = backend.snapshot(20);
    assert!(
        coordinator
            .process_packet(valid_packet, &mut backend)
            .is_ignored()
    );
    let after_duplicate = backend.snapshot(20);
    assert_eq!(after_valid, after_duplicate);

    assert_eq!(coordinator.metrics().invalid_packets, 2);
    assert!(coordinator.metrics().invalid_corrections >= 2);
    assert!(coordinator.metrics().epoch_mismatches >= 1);
    assert_eq!(coordinator.metrics().duplicate_packets, 1);
    assert!(world.quarantine().is_empty());
}

#[test]
fn repeated_real_rapier_rollbacks_meet_2ms_budget_gate() {
    let mut world = make_world();
    let (body, collider) = insert_player(&mut world, 0.0);
    let config = RollbackConfig {
        history_capacity: 256,
        max_replay_steps: 16,
        entity_id: ENTITY_ID,
        collision_epoch: COLLISION_EPOCH,
        ..RollbackConfig::default()
    };
    let mut coordinator = RollbackCoordinator::new(config);
    let mut backend = RapierRollbackBackend::new(&mut world, body, collider);

    coordinator
        .record_frame(PredictionFrame {
            tick: 0,
            state: backend.snapshot(0),
            input: PlayerInput::NEUTRAL,
        })
        .unwrap();
    for tick in 1..=120u64 {
        let state = backend.step_input(&PlayerInput::forward_x(), tick);
        coordinator
            .record_frame(PredictionFrame {
                tick,
                state,
                input: PlayerInput::forward_x(),
            })
            .unwrap();
    }

    let mut samples_ns = Vec::with_capacity(120);
    for sequence in 1..=120u64 {
        let target_tick = 112;
        let state = coordinator.frame_at(target_tick).unwrap().state;
        let packet = AuthorityPacket {
            sequence,
            ack_tick: target_tick - 1,
            server_tick: target_tick,
            state,
        };
        let started = Instant::now();
        let outcome = coordinator.process_packet(packet, &mut backend);
        let elapsed_ns = started.elapsed().as_nanos() as u64;
        assert!(
            outcome.applied(),
            "timing rollback {sequence} failed: {outcome:?}"
        );
        samples_ns.push(elapsed_ns);
        coordinator.record_rollback_ns(elapsed_ns);
    }

    let p50 = percentile_ns(&samples_ns, 0.50).unwrap();
    let p99 = percentile_ns(&samples_ns, 0.99).unwrap();
    let max_ns = *samples_ns.iter().max().unwrap();
    let strict = std::env::var("NETWORK_ROLLBACK_STRICT_TIMING").as_deref() == Ok("1");

    assert!(coordinator.metrics().replay_steps_max == 8);
    assert_eq!(coordinator.metrics().budget_violations, 0);
    if strict {
        assert!(
            max_ns <= ROLLBACK_FRAME_BUDGET_NS,
            "max rollback {max_ns} ns exceeds 2 ms budget; p50={p50}, p99={p99}"
        );
    }

    write_optional_report(
        "network-rollback-timing.json",
        json!({
            "scenario": "repeated_real_rapier_rollback_timing",
            "samples": samples_ns.len(),
            "replay_steps_per_rollback": 8,
            "p50_ns": p50,
            "p99_ns": p99,
            "max_ns": max_ns,
            "budget_ns": ROLLBACK_FRAME_BUDGET_NS,
            "p99_budget_passed": p99 <= ROLLBACK_FRAME_BUDGET_NS,
            "max_budget_passed": max_ns <= ROLLBACK_FRAME_BUDGET_NS,
            "strict_asserted": strict,
            "budget_violations": coordinator.metrics().budget_violations,
        }),
    );

    println!(
        "rollback timing: p50={p50} ns, p99={p99} ns, max={max_ns} ns (budget {} ns, strict={strict})",
        ROLLBACK_FRAME_BUDGET_NS
    );
}
