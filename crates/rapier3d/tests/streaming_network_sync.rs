//! End-to-end verification for concurrent chunk streaming and network sync.
//!
//! The test drives a real `rapier3d::PhysicsWorld`: static chunk colliders are
//! installed through the bounded coordinator, a dynamic ball crosses chunk
//! seams, versioned snapshots are ingested while loading is in progress, and a
//! serialized world is restored after a simulated disconnect.

use rapier3d::prelude::*;
use rapier3d::streaming_sync::*;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;
use std::time::Instant;

const CHUNK_SPACING: f32 = 4.0;
const PLAYER_RADIUS: f32 = 0.25;
const PLAYER_SPEED: f32 = 1.5;

struct FixedPayload;

impl ChunkPayloadSource for FixedPayload {
    fn payload(&self, spec: &ChunkSpec) -> Vec<u8> {
        vec![0x42; spec.payload_bytes as usize]
    }
}

fn chunk_spec(id: i32) -> ChunkSpec {
    let center_x = id as f64 * CHUNK_SPACING as f64;
    ChunkSpec {
        id: ChunkId::new(id, 0, 0),
        revision: (id + 1_000).max(0) as u64,
        payload_bytes: 256,
        decode_work: 96,
        colliders: vec![ColliderBox::new([center_x, -0.25, 0.0], [2.0, 0.25, 4.0])],
    }
}

fn acceptance_config() -> StreamingConfig {
    StreamingConfig {
        max_pending_chunks: 128,
        max_in_flight: 4,
        max_decode_work_per_frame: 64,
        max_apply_chunks_per_frame: 1,
        max_apply_colliders_per_frame: 1,
        memory_limit_bytes: 16 * 1024 * 1024,
        max_pending_snapshots: 32,
        ..StreamingConfig::default()
    }
}

fn chunk_id_at_x(x: Real) -> i32 {
    (x / CHUNK_SPACING).floor() as i32
}

struct RapierChunkBackend<'a> {
    world: &'a mut PhysicsWorld,
    handles: BTreeMap<ChunkId, RigidBodyHandle>,
}

impl<'a> RapierChunkBackend<'a> {
    fn new(world: &'a mut PhysicsWorld) -> Self {
        Self {
            world,
            handles: BTreeMap::new(),
        }
    }
}

impl<'a> ChunkBackend for RapierChunkBackend<'a> {
    type Receipt = RigidBodyHandle;

    fn apply_chunk(&mut self, chunk: &PreparedChunk) -> Result<Self::Receipt, StreamingSyncError> {
        let box_collider = chunk.spec.colliders.first().ok_or_else(|| {
            StreamingSyncError::BackendApplyFailed("chunk has no collider".into())
        })?;
        let body = RigidBodyBuilder::fixed()
            .translation(Vector::new(
                box_collider.center[0] as Real,
                box_collider.center[1] as Real,
                box_collider.center[2] as Real,
            ))
            .user_data(chunk.spec.id.encode_user_data())
            .build();
        let collider = ColliderBuilder::cuboid(
            box_collider.half_extents[0] as Real,
            box_collider.half_extents[1] as Real,
            box_collider.half_extents[2] as Real,
        )
        .friction(0.0)
        .build();
        let (handle, _) = self.world.insert(body, collider);
        self.handles.insert(chunk.spec.id, handle);
        Ok(handle)
    }

    fn remove_chunk(
        &mut self,
        id: ChunkId,
        receipt: Self::Receipt,
    ) -> Result<(), StreamingSyncError> {
        self.world.remove_body(receipt);
        self.handles.remove(&id);
        Ok(())
    }

    fn refresh_collisions(&mut self) -> Result<(), StreamingSyncError> {
        // The surrounding frame calls `PhysicsWorld::step` immediately after
        // the batch, which performs collision detection and integration together.
        Ok(())
    }

    fn recover_receipt(&mut self, id: ChunkId) -> Option<Self::Receipt> {
        for (handle, body) in self.world.bodies.iter() {
            if ChunkId::decode_user_data(body.user_data) == id {
                return Some(handle);
            }
        }
        self.handles.get(&id).copied()
    }
}

fn install_chunks(
    world: &mut PhysicsWorld,
    coordinator: &mut StreamingSyncCoordinator<RigidBodyHandle>,
    ids: impl IntoIterator<Item = i32>,
) {
    let ids: Vec<i32> = ids.into_iter().collect();
    let source = FixedPayload;
    let mut backend = RapierChunkBackend::new(world);

    for id in ids.iter().copied() {
        coordinator
            .enqueue_spec(chunk_spec(id))
            .expect("initial chunk enqueue");
    }

    for _ in 0..10_000 {
        coordinator.pump_loading(1_000, &source);
        let report = coordinator
            .apply_ready(&mut backend)
            .expect("initial chunk application");
        if coordinator.active_count() >= ids.len() && coordinator.ready_count() == 0 {
            return;
        }
        if report.applied == 0
            && coordinator.queued_count() == 0
            && coordinator.in_flight_count() == 0
            && coordinator.ready_count() == 0
        {
            panic!("chunk loading stalled");
        }
    }
    panic!("chunk loading did not finish");
}

fn write_optional_report(report: &serde_json::Value) {
    if std::env::var("STREAMING_SYNC_REPORT").is_err() {
        return;
    }
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/verify");
    fs::create_dir_all(&directory).expect("create verification directory");
    let path = directory.join("streaming-network-sync.json");
    fs::write(
        path,
        serde_json::to_vec_pretty(report).expect("encode report"),
    )
    .expect("write verification report");
}

#[test]
fn concurrent_streaming_and_sync_keep_position_and_contacts_consistent() {
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 1.0 / 60.0;

    let player_start = Vector::new(-8.0, 0.5, 0.0);
    let (player, player_collider) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(player_start)
            .linvel(Vector::new(PLAYER_SPEED, 0.0, 0.0)),
        ColliderBuilder::ball(PLAYER_RADIUS)
            .friction(0.0)
            .restitution(0.0),
    );

    let mut coordinator: StreamingSyncCoordinator<RigidBodyHandle> =
        StreamingSyncCoordinator::new(acceptance_config());
    install_chunks(&mut world, &mut coordinator, -4..=4);

    for _ in 0..240 {
        world.step();
    }
    let mut baseline_ns = Vec::with_capacity(360);
    for _ in 0..360 {
        let start = Instant::now();
        world.step();
        baseline_ns.push(start.elapsed().as_nanos() as u64);
    }

    let source = FixedPayload;
    let mut server = SyncServer::new(256);
    let mut inbox: VecDeque<(u32, NetworkSnapshot)> = VecDeque::new();
    let mut loading_ns = Vec::new();
    let mut accepted_x_series = Vec::new();
    let mut deferred_actions = 0usize;
    let mut accepted_actions = 0usize;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    let gate_seq = std::cell::Cell::new(0u64);

    for frame in 0..900u32 {
        while let Some((delivery_frame, _)) = inbox.front() {
            if *delivery_frame > frame {
                break;
            }
            let (_, snapshot) = inbox.pop_front().expect("inbox entry");
            match coordinator.receive_network(snapshot) {
                ReconciliationAction::Accepted { .. } => accepted_actions += 1,
                ReconciliationAction::Deferred { .. } => deferred_actions += 1,
                _ => {}
            }
        }

        if frame == 150 {
            let position = world.bodies[player].translation();
            let state = PlayerState {
                entity_id: 42,
                tick: frame as u64,
                position: [position.x as f64, position.y as f64, position.z as f64],
                velocity: [PLAYER_SPEED as f64, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                collision_revision: coordinator.collision_revision() + 1,
                required_chunk: ChunkId::new(chunk_id_at_x(position.x), 0, 0),
            };
            let gate = server.publish(state, frame as u64);
            gate_seq.set(gate.seq);
            let action = coordinator.receive_network(gate);
            assert!(
                matches!(action, ReconciliationAction::Deferred { .. }),
                "future collision snapshot should be deferred: {action:?}"
            );
            deferred_actions += 1;
        }

        if frame % 30 == 0 {
            let position = world.bodies[player].translation();
            let center_id = chunk_id_at_x(position.x);
            for id in center_id - 1..=center_id + 5 {
                let _ = coordinator.enqueue_spec(chunk_spec(id));
            }
        }

        let frame_start = Instant::now();
        let pump = coordinator.pump_loading(acceptance_config().max_decode_work_per_frame, &source);
        let mut backend = RapierChunkBackend::new(&mut world);
        let _apply = coordinator
            .apply_ready(&mut backend)
            .expect("concurrent chunk apply");
        if frame % 300 == 299 {
            let position = backend.world.bodies[player].translation();
            coordinator
                .evict_far(
                    ChunkId::new(chunk_id_at_x(position.x), 0, 0),
                    12,
                    &mut backend,
                )
                .expect("chunk eviction");
        }
        drop(backend);

        world.step();
        let elapsed_ns = frame_start.elapsed().as_nanos() as u64;
        loading_ns.push(elapsed_ns);
        coordinator.record_frame(elapsed_ns, pump.work_consumed, true);

        let position = world.bodies[player].translation();
        min_y = min_y.min(position.y);
        max_y = max_y.max(position.y);
        if let Some(snapshot) = coordinator.sync().last_accepted() {
            accepted_x_series.push(snapshot.player.position[0]);
        }

        if frame % 3 == 0 {
            let position = world.bodies[player].translation();
            let state = PlayerState {
                entity_id: 42,
                tick: frame as u64,
                position: [position.x as f64, position.y as f64, position.z as f64],
                velocity: [
                    world.bodies[player].linvel().x as f64,
                    world.bodies[player].linvel().y as f64,
                    world.bodies[player].linvel().z as f64,
                ],
                rotation: [0.0, 0.0, 0.0, 1.0],
                collision_revision: coordinator.collision_revision(),
                required_chunk: ChunkId::new(chunk_id_at_x(position.x), 0, 0),
            };
            let snapshot = server.publish(state, frame as u64);
            if snapshot.seq % 23 != 0 {
                inbox.push_back((frame + 3, snapshot));
            }
        }
    }

    for _ in 0..200 {
        coordinator.pump_loading(1_000, &source);
        let mut backend = RapierChunkBackend::new(&mut world);
        let report = coordinator.apply_ready(&mut backend).unwrap();
        drop(backend);
        if report.applied == 0
            && coordinator.ready_count() == 0
            && coordinator.in_flight_count() == 0
            && coordinator.queued_count() == 0
        {
            break;
        }
    }
    world.step();

    assert!(coordinator.sync().applied_seq() >= gate_seq.get());
    assert!(deferred_actions > 0);
    assert!(accepted_actions > 10);
    assert!(coordinator.active_count() >= 9);
    assert!(coordinator.memory().peak_bytes() <= acceptance_config().memory_limit_bytes);
    assert_eq!(coordinator.metrics().work_budget_violations(), 0);
    assert!(world.quarantine().is_empty());

    let final_position = world.bodies[player].translation();
    assert!(
        final_position.x > player_start.x + 12.0,
        "player did not advance: {final_position:?}"
    );
    assert!(final_position.y.is_finite());
    assert!(min_y > 0.12, "player sank through collider, min_y={min_y}");
    assert!(max_y < 0.8, "player lost contact and jumped, max_y={max_y}");

    let has_contact = world
        .contact_pairs_with(player_collider)
        .any(|pair| !pair.manifolds().is_empty());
    assert!(
        has_contact,
        "player has no contact manifold after concurrent streaming"
    );

    for window in accepted_x_series.windows(2) {
        assert!(
            window[1] + 1e-6 >= window[0],
            "network reconciliation moved player backward: {} -> {}",
            window[0],
            window[1]
        );
    }

    let p99 = evaluate_p99(
        &baseline_ns,
        &loading_ns,
        acceptance_config().p99_ratio_limit,
    )
    .expect("P99 samples");
    if std::env::var("STREAMING_SYNC_STRICT_TIMING").as_deref() == Ok("1") {
        assert!(
            p99.passed,
            "loading P99 ratio {:.3} exceeded {}",
            p99.ratio, p99.limit
        );
    }

    let report = serde_json::json!({
        "scenario": "concurrent_streaming_network_sync",
        "frames": 900,
        "baseline_p99_ns": p99.baseline_p99_ns,
        "loading_p99_ns": p99.loading_p99_ns,
        "p99_ratio": p99.ratio,
        "p99_limit": p99.limit,
        "p99_passed_policy": p99.passed,
        "strict_timing_asserted": std::env::var("STREAMING_SYNC_STRICT_TIMING").as_deref() == Ok("1"),
        "memory_peak_bytes": coordinator.memory().peak_bytes(),
        "memory_limit_bytes": acceptance_config().memory_limit_bytes,
        "memory_passed": coordinator.memory().peak_bytes() <= acceptance_config().memory_limit_bytes,
        "max_work_units_per_frame": coordinator.metrics().max_work_units_per_frame(),
        "work_budget_violations": coordinator.metrics().work_budget_violations(),
        "active_chunks": coordinator.active_count(),
        "accepted_network_actions": accepted_actions,
        "deferred_network_actions": deferred_actions,
        "min_player_y": min_y,
        "max_player_y": max_y,
        "final_player_position": [final_position.x, final_position.y, final_position.z],
        "contact_manifold_present": has_contact,
        "quarantine_empty": world.quarantine().is_empty(),
    });
    write_optional_report(&report);
    if std::env::var("STREAMING_SYNC_REPORT").is_ok() {
        println!("streaming sync report: {report}");
    }
}

#[test]
fn two_hour_network_session_has_no_sequence_drift() {
    let mut coordinator: StreamingSyncCoordinator<()> =
        StreamingSyncCoordinator::new(StreamingConfig::default());
    let mut server = SyncServer::new(1_024);
    let fixed_dt = 1.0 / 60.0;
    let steps = 60 * 60 * 2 * 60;
    let mut max_position_error = 0.0_f64;
    let mut last_x = 0.0_f64;

    for tick in 0..steps {
        if tick % 60 != 0 {
            continue;
        }
        let expected_x = tick as f64 * fixed_dt;
        let state = PlayerState {
            entity_id: 7,
            tick: tick as u64,
            position: [expected_x, PLAYER_RADIUS as f64 + 0.001, 0.0],
            velocity: [1.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            collision_revision: 0,
            required_chunk: ChunkId::new(0, 0, 0),
        };
        let snapshot = server.publish(state, tick as u64);
        let action = coordinator.receive_network(snapshot);
        assert!(matches!(action, ReconciliationAction::Accepted { .. }));
        let accepted = coordinator
            .sync()
            .last_accepted()
            .expect("accepted snapshot");
        max_position_error =
            max_position_error.max((accepted.player.position[0] - expected_x).abs());
        assert!(accepted.player.position[0] + 1e-12 >= last_x);
        last_x = accepted.player.position[0];
    }

    assert_eq!(coordinator.sync().accepted_count(), 7_200);
    assert!(max_position_error < 1e-12);
}

#[test]
#[cfg(feature = "serde-serialize")]
fn reconnect_restores_rapier_world_and_catch_up_snapshots() {
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 1.0 / 60.0;
    let (player, player_collider) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(-4.0, 0.5, 0.0))
            .linvel(Vector::new(PLAYER_SPEED, 0.0, 0.0)),
        ColliderBuilder::ball(PLAYER_RADIUS).friction(0.0),
    );

    let mut coordinator: StreamingSyncCoordinator<RigidBodyHandle> =
        StreamingSyncCoordinator::new(acceptance_config());
    install_chunks(&mut world, &mut coordinator, -2..=2);

    let source = FixedPayload;
    let mut server = SyncServer::new(128);
    for frame in 0..180u32 {
        coordinator.pump_loading(64, &source);
        {
            let mut backend = RapierChunkBackend::new(&mut world);
            coordinator.apply_ready(&mut backend).unwrap();
        }
        world.step();

        if frame % 3 == 0 {
            let position = world.bodies[player].translation();
            let state = PlayerState {
                entity_id: 42,
                tick: frame as u64,
                position: [position.x as f64, position.y as f64, position.z as f64],
                velocity: [PLAYER_SPEED as f64, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                collision_revision: coordinator.collision_revision(),
                required_chunk: ChunkId::new(chunk_id_at_x(position.x), 0, 0),
            };
            let snapshot = server.publish(state, frame as u64);
            coordinator.receive_network(snapshot);
        }
    }

    let checkpoint = coordinator.create_checkpoint(180);
    let physics_bytes = bincode::serialize(&world).expect("serialize physics world");
    let disconnected_position = world.bodies[player].translation();
    let applied_seq = checkpoint.applied_seq;
    coordinator.disconnect(180);

    let mut restored_world: PhysicsWorld =
        bincode::deserialize(&physics_bytes).expect("deserialize physics world");
    assert_eq!(
        restored_world.bodies[player].translation(),
        disconnected_position
    );

    let mut restored_coordinator: StreamingSyncCoordinator<RigidBodyHandle> =
        StreamingSyncCoordinator::new(acceptance_config());
    {
        let mut backend = RapierChunkBackend::new(&mut restored_world);
        restored_coordinator
            .restore_checkpoint(&checkpoint, &mut backend)
            .expect("restore coordinator and backend receipts");
        assert_eq!(restored_coordinator.active_count(), 5);
    }
    restored_coordinator.reconnect();

    let current = restored_world.bodies[player].translation();
    for extra in 1..=10u64 {
        let state = PlayerState {
            entity_id: 42,
            tick: 180 + extra,
            position: [
                current.x as f64 + extra as f64 * 0.016,
                current.y as f64,
                current.z as f64,
            ],
            velocity: [PLAYER_SPEED as f64, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            collision_revision: restored_coordinator.collision_revision(),
            required_chunk: ChunkId::new(chunk_id_at_x(current.x), 0, 0),
        };
        server.publish(state, 180 + extra);
    }

    let recovery = server.recovery_for(applied_seq);
    assert_eq!(recovery.len(), 10);
    let mut recovered_accepted = 0;
    for snapshot in recovery {
        if matches!(
            restored_coordinator.receive_network(snapshot),
            ReconciliationAction::Accepted { .. }
        ) {
            recovered_accepted += 1;
        }
    }
    assert_eq!(recovered_accepted, 10);

    for _ in 0..60 {
        restored_world.step();
    }
    let restored_position = restored_world.bodies[player].translation();
    assert!(restored_position.x > disconnected_position.x);
    assert!(restored_position.y > 0.12 && restored_position.y < 0.8);
    assert!(restored_world.quarantine().is_empty());
    assert!(
        restored_world
            .contact_pairs_with(player_collider)
            .any(|pair| !pair.manifolds().is_empty())
    );

    let report = serde_json::json!({
        "scenario": "reconnect_restore",
        "checkpoint_applied_seq": applied_seq,
        "restored_active_chunks": restored_coordinator.active_count(),
        "recovered_snapshots": recovered_accepted,
        "disconnected_position": [disconnected_position.x, disconnected_position.y, disconnected_position.z],
        "restored_position_after_60_steps": [restored_position.x, restored_position.y, restored_position.z],
        "contact_manifold_present": restored_world
            .contact_pairs_with(player_collider)
            .any(|pair| !pair.manifolds().is_empty()),
        "quarantine_empty": restored_world.quarantine().is_empty(),
    });
    if std::env::var("STREAMING_SYNC_REPORT").is_ok() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/verify");
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("streaming-reconnect-sync.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    if std::env::var("STREAMING_SYNC_REPORT").is_ok() {
        println!("reconnect report: {report}");
    }
}
