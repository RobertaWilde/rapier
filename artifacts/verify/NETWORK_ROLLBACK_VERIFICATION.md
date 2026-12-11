# UID 82174 网络预测与回滚验证记录

## 实现

- `src/network_rollback.rs`：新增 `no_std + alloc` 的确定性预测/回滚内核。
  - `RollbackCoordinator` 维护固定 tick 的有界历史环、输入记录、权威包校验、回滚计划和执行结果。
  - `ActorSnapshot` 同时保存位姿、四元数、线速度、角速度、睡眠状态和碰撞布局 epoch；回滚恢复完整物理状态，而不是只改渲染位置。
  - `RollbackBackend` 由宿主桥接到真实 `rapier3d::PhysicsWorld`；回滚后按历史输入逐 tick 重放，并把后端返回的新状态写回历史。
  - 线上格式包含 magic、版本、长度边界、FNV-1a 校验和；语义校验拒绝 NaN/Inf、非单位四元数、超速、错误 collision epoch、重复/乱序序号、过旧历史、超长重放和不可能位移。
  - `threading::SharedPacketInbox` 使用 `std::sync::Mutex` 作为网络线程到仿真线程的唯一入口；物理世界始终只在仿真线程访问。
  - 默认历史 192 tick、单次最多重放 96 tick、时间预算 2 ms；长会话使用环形缓冲和 `u64` 计数器，不保留无限历史。
- `crates/rapier3d/tests/network_prediction_rollback.rs`：4 个真实 Rapier 端到端测试。
- `src/lib.rs`：注册 `network_rollback` 模块。
- `artifacts/verify/run-network-rollback-checks.sh`：一键复现格式、f32/f64 单测、严格计时端到端和 Clippy。

## 需求映射

| 要求 | 验证 | 结果 |
| --- | --- | --- |
| 回滚后物理状态与预测一致，不再只改位置导致穿墙 | `rollback_restores_full_physics_state_and_matches_reference_replay` | 通过；恢复 tick 24 的完整状态并重放 6 个输入，实时 Rapier 世界与独立参考世界逐字段误差 ≤ `2e-3`，实际位置差约 `3e-8`；最终球心 `x=-0.746670`，接触边 `x=-0.246670`，墙左面 `x=-0.25`，存在 contact manifold，`quarantine` 为空 |
| 回滚开销不超过每帧 2 ms | `repeated_real_rapier_rollbacks_meet_2ms_budget_gate`，`NETWORK_ROLLBACK_STRICT_TIMING=1` | 通过；120 次真实 Rapier 回滚，每次恢复 + 8 步重放；最终归档调试构建测得 p50=`19,801 ns`、p99=`46,621 ns`、max=`47,882 ns`，均小于 `2,000,000 ns`；`budget_violations=0` |
| 并发回滚无竞争 | `concurrent_network_ingress_and_frame_rollbacks_have_no_race` 与库测试 `shared_inbox_decodes_concurrent_producers_without_race` | 通过；6 个生产者线程推送 1,440 个包（960 个合法结构但 epoch 不匹配，480 个坏字节），主线程 180 帧排空收件箱并执行 6 次定时回滚；线程全部正常 join，队列清空，历史长度 `181 ≤ 256`，世界 quarantine 为空 |
| 异常包可忽略 | `anomalous_packets_are_ignored_without_changing_rapier_state` 与 `malformed_packets_are_rejected` | 通过；截断、坏 magic、坏校验和、NaN、超远传送、错误 epoch、未来 tick、重复序号均被忽略；忽略前后 Rapier `ActorSnapshot` 完全一致，重复合法包只执行一次 |
| 连续两小时不累积 | `network_rollback::tests::two_hour_session_keeps_ring_and_counters_bounded`，并由 f32/f64 双跑 | 通过；按 60 Hz 模拟 `432,000` tick（2 小时），每 60 tick 回滚一次、每次重放 6 步；共 `7,200` 次回滚、`43,200` 重放步；历史始终 ≤ 64，结束时最旧/最新 tick 正确，忽略包为 0，计数器无增长 |
| 不破坏既有引擎测试 | `cargo test -p rapier3d --lib` | 通过；90 个库测试全部通过，其中新增 9 个 |
| f64、serde 特性与严格 lint | `cargo test -p rapier3d-f64 --lib network_rollback`；`cargo test -p rapier3d --features serde-serialize --test network_prediction_rollback`；两个 Clippy 目标 `-D warnings`；`rustfmt --check` | 全部通过 |

机器可读报告：

- `artifacts/verify/network-rollback-consistency.json`
- `artifacts/verify/network-rollback-timing.json`
- `artifacts/verify/network-rollback-concurrency.json`
- `artifacts/verify/logs/run-network-rollback-final.log`

## 复现命令

```bash
./artifacts/verify/run-network-rollback-checks.sh
```

单独运行端到端严格计时：

```bash
CARGO_HOME=/home/dev/.cargo RUSTUP_HOME=/home/dev/.rustup \
PATH=/home/dev/.rustup/toolchains/1.97.1-x86_64-unknown-linux-gnu/bin:$PATH \
CARGO_NET_OFFLINE=true \
NETWORK_ROLLBACK_REPORT=1 NETWORK_ROLLBACK_STRICT_TIMING=1 \
cargo test -p rapier3d --test network_prediction_rollback -- --test-threads=1 --nocapture
```

## 上线标定说明

本次 2 ms 数据来自小型确定性墙/球场景的 debug 构建，用于证明状态交接、有界重放和预算门禁的接线正确。真实大世界中应保留 `RollbackConfig::max_replay_steps` 作为硬上限，并在目标 CPU、发布优化构建和完整场景下用 `RollbackMetrics::record_rollback_ns` 采集 P99/max；若一次校正超过预算，协调器会拒绝长重放并要求宿主改用完整世界快照或分帧追赶。
