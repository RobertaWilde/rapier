use rapier3d::prelude::*;
use std::time::Instant;

fn config(max_fragments: usize, max_per_impact: usize) -> FragmentConfig {
    FragmentConfig {
        max_fragments,
        max_fragments_per_impact: max_per_impact,
        min_impulse: 10.0,
        max_fragment_volume: 2.0,
        small_fragment_volume: 0.01,
        max_small_fragments: 8,
        ..FragmentConfig::default()
    }
}

fn large_candidate(index: usize) -> FragmentCandidate {
    let x = (index % 100) as Real * 0.02;
    let z = (index / 100) as Real * 0.02;
    FragmentCandidate::new(0.5, Vector::new(x, 0.0, z), 0.008)
}

fn small_candidate(index: usize) -> FragmentCandidate {
    FragmentCandidate::new(0.005, Vector::new(index as Real * 0.001, 0.0, 0.0), 0.002)
}

fn impact(
    impulse: Real,
    candidates: impl IntoIterator<Item = FragmentCandidate>,
) -> FragmentImpact {
    FragmentImpact::new(impulse, Vector::ZERO, 0.0).with_fragments(candidates)
}

#[test]
fn impulse_and_volume_gate_fragment_generation() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(config(8, 8));

    let low = world.impact_fragments(&impact(5.0, [large_candidate(0)]));
    assert!(low.impulse_below_threshold);
    assert!(low.accepted.is_empty());
    assert_eq!(world.fragments.active_count(), 0);

    let oversized = world.impact_fragments(&impact(
        100.0,
        [FragmentCandidate::new(3.0, Vector::ZERO, 0.1)],
    ));
    assert_eq!(oversized.oversized_fragments, 1);
    assert!(oversized.accepted.is_empty());

    let accepted = world.impact_fragments(&impact(100.0, [large_candidate(0)]));
    assert_eq!(accepted.accepted.len(), 1);
    assert_eq!(world.fragments.active_count(), 1);
    let record = world.fragments.table.get(accepted.accepted[0]).unwrap();
    assert_eq!(record.volume, 0.5);
    assert_eq!(record.spawn_time, 0.0);
    assert_eq!(record.merge_target, None);
    assert!(record.body.is_some());
    assert!(record.collider.is_some());
}

#[test]
fn exhausted_budget_rejects_before_body_creation() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(config(2, 8));
    let first = world.impact_fragments(&impact(100.0, (0..2).map(large_candidate)));
    assert_eq!(first.accepted.len(), 2);
    assert_eq!(world.bodies.len(), 2);

    let second = world.impact_fragments(&impact(100.0, (0..5).map(large_candidate)));
    assert!(second.budget_exhausted);
    assert!(second.accepted.is_empty());
    assert_eq!(second.budget_rejected_fragments, 5);
    assert_eq!(world.fragments.active_count(), 2);
    assert_eq!(world.bodies.len(), 2);
    assert_eq!(world.colliders.len(), 2);
}

#[test]
fn overlapping_small_fragments_merge_and_keep_a_target() {
    let mut fragments = FragmentSet::new(config(8, 8));
    let first =
        fragments.request_fragment(FragmentRequest::new(100.0, 0.006, Vector::ZERO, 0.1, 0.0));
    let FragmentDecision::Spawned(first) = first else {
        panic!("first small fragment should occupy its slot");
    };
    fragments.set_config(FragmentConfig {
        max_small_fragments: 1,
        ..fragments.config().clone()
    });

    let second =
        fragments.request_fragment(FragmentRequest::new(100.0, 0.006, Vector::ZERO, 0.1, 0.0));
    let FragmentDecision::Merged { source, target } = second else {
        panic!("overlapping small fragment should merge");
    };
    assert_eq!(target, first);
    assert_eq!(fragments.active_count(), 1);
    assert_eq!(fragments.active_small_count(), 0);
    assert_eq!(
        fragments.table.get(source).unwrap().merge_target,
        Some(target)
    );
    assert_eq!(fragments.table.get(target).unwrap().volume, 0.012);
    assert_eq!(fragments.resolve_merge_target(source), Some(target));
}

#[test]
fn excess_small_candidates_are_absorbed_by_one_existing_target() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(FragmentConfig {
        max_small_fragments: 1,
        ..config(8, 8)
    });
    let first = world.impact_fragments(&impact(100.0, [small_candidate(0)]));
    assert_eq!(first.accepted.len(), 1);
    let target = first.accepted[0];

    let second = world.impact_fragments(&impact(100.0, (0..4).map(small_candidate)));
    assert!(second.accepted.is_empty());
    assert_eq!(second.coalesced_fragments, 4);
    assert_eq!(world.fragments.active_count(), 1);
    assert_eq!(world.bodies.len(), 1);
    let volume = world.fragments.table.get(target).unwrap().volume;
    assert!((volume - 0.025).abs() < 1.0e-6);
}

#[test]
fn sleeping_fragments_keep_their_budget_slot() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.fragments = FragmentSet::new(config(4, 4));
    let outcome = world.impact_fragments(&impact(100.0, (0..2).map(large_candidate)));
    assert_eq!(outcome.accepted.len(), 2);

    for handle in &outcome.accepted {
        let body = world.fragments.table.get(*handle).unwrap().body.unwrap();
        world.bodies[body].sleep();
    }
    for _ in 0..200 {
        world.step();
    }

    assert_eq!(world.fragments.active_count(), 2);
    assert_eq!(world.bodies.len(), 2);
    assert_eq!(world.fragments.remaining_capacity(), 2);
}

#[test]
fn step_enforces_a_lowered_small_fragment_limit() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(config(8, 8));
    let first = world.impact_fragments(&impact(100.0, [small_candidate(0)]));
    let second = world.impact_fragments(&impact(100.0, [small_candidate(1)]));
    assert_eq!(first.accepted.len() + second.accepted.len(), 2);
    assert_eq!(world.fragments.active_small_count(), 2);

    world.fragments.set_config(FragmentConfig {
        max_small_fragments: 1,
        ..world.fragments.config().clone()
    });
    world.step();

    assert_eq!(world.fragments.active_small_count(), 1);
    assert_eq!(world.fragments.active_count(), 1);
    assert_eq!(world.bodies.len(), 1);
}

#[test]
fn overlapping_fragments_have_no_fragment_fragment_contacts() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(config(8, 8));
    let candidates = (0..2).map(|_| FragmentCandidate::new(0.5, Vector::ZERO, 0.5));
    let outcome = world.impact_fragments(&impact(100.0, candidates));
    assert_eq!(outcome.accepted.len(), 2);
    world.step();

    let fragment_colliders: Vec<_> = outcome
        .accepted
        .iter()
        .filter_map(|handle| world.fragments.table.get(*handle)?.collider)
        .collect();
    let touches_each_other = world.narrow_phase.contact_pairs().any(|pair| {
        fragment_colliders.contains(&pair.collider1) && fragment_colliders.contains(&pair.collider2)
    });
    assert!(!touches_each_other);
}

#[cfg(feature = "serde-serialize")]
#[test]
fn fragment_budget_and_table_survive_snapshots() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(config(2, 2));
    let outcome = world.impact_fragments(&impact(100.0, (0..2).map(large_candidate)));
    assert_eq!(outcome.accepted.len(), 2);

    let bytes = bincode::serialize(&world).unwrap();
    let mut restored: PhysicsWorld = bincode::deserialize(&bytes).unwrap();
    assert_eq!(restored.fragments.active_count(), 2);
    assert_eq!(restored.fragments.remaining_capacity(), 0);
    for handle in &outcome.accepted {
        assert!(restored.fragments.table.get(*handle).unwrap().active);
    }

    let rejected = restored.impact_fragments(&impact(100.0, [large_candidate(2)]));
    assert!(rejected.budget_exhausted);
    assert!(rejected.accepted.is_empty());
}

#[test]
fn one_massive_impact_is_capped_and_coalesced_before_spawning() {
    let mut world = PhysicsWorld::new();
    world.fragments = FragmentSet::new(FragmentConfig {
        max_fragments: 100,
        max_fragments_per_impact: 50,
        max_small_fragments: 10,
        ..config(100, 50)
    });
    let outcome = world.impact_fragments(&impact(100.0, (0..10_000).map(small_candidate)));

    assert!(outcome.budget_exhausted);
    assert_eq!(outcome.budget_rejected_fragments, 9_950);
    assert!(outcome.coalesced_fragments > 0);
    assert!(world.fragments.active_count() <= 10);
    assert!(world.bodies.len() <= 10);
    assert_eq!(world.fragments.active_count(), world.bodies.len());
}

#[test]
fn five_thousand_overlapping_fragments_step_under_four_milliseconds() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.fragments = FragmentSet::new(FragmentConfig {
        max_fragments: 5_000,
        max_fragments_per_impact: 5_000,
        max_small_fragments: 5_000,
        ..config(5_000, 5_000)
    });
    let candidates = (0..5_000).map(|index| {
        let x = (index % 100) as Real * 0.003;
        let z = (index / 100) as Real * 0.003;
        FragmentCandidate::new(0.05, Vector::new(x, 0.0, z), 0.0015)
    });
    let outcome = world.impact_fragments(&impact(100.0, candidates));
    assert_eq!(outcome.accepted.len(), 5_000);
    assert_eq!(world.fragments.active_count(), 5_000);

    for _ in 0..3 {
        world.step();
    }

    let mut samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let start = Instant::now();
        world.step();
        samples.push(start.elapsed().as_secs_f64() * 1_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let fastest = samples[0];
    assert!(
        fastest <= 4.0,
        "5000-fragment fastest step was {fastest:.3} ms (samples: {samples:?})"
    );
}
