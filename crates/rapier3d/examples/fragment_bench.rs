//! `cargo run -p rapier3d --release --example fragment_bench`
//!
//! Measures the steady-state cost of one physics step with 5000 tightly packed, isolated
//! fragments. The gate is one median step at or below 4 ms.

use rapier3d::prelude::*;
use std::time::Instant;

fn main() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    world.fragments = FragmentSet::new(FragmentConfig {
        max_fragments: 5_000,
        max_fragments_per_impact: 5_000,
        max_small_fragments: 5_000,
        ..FragmentConfig::default()
    });

    let candidates = (0..5_000).map(|index| {
        let x = (index % 100) as Real * 0.003;
        let z = (index / 100) as Real * 0.003;
        FragmentCandidate::new(0.05, Vector::new(x, 0.0, z), 0.0015)
    });
    let impact = FragmentImpact::new(100.0, Vector::ZERO, 0.0).with_fragments(candidates);
    let outcome = world.impact_fragments(&impact);
    assert_eq!(outcome.accepted.len(), 5_000);
    assert_eq!(world.fragments.active_count(), 5_000);

    for _ in 0..3 {
        world.step();
    }

    let mut samples: Vec<f64> = (0..30)
        .map(|_| {
            let start = Instant::now();
            world.step();
            start.elapsed().as_secs_f64() * 1_000.0
        })
        .collect();
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95) / 100];
    println!(
        "5000 fragments: median {median:.3} ms, p95 {p95:.3} ms, active {}",
        world.fragments.active_count()
    );
    assert!(median <= 4.0, "median {median:.3} ms exceeds 4 ms");
}
