# UID 82144 验证记录

## 实现

- `src/streaming_sync.rs`：新增 `no_std + alloc` 协调核心，包含分块网格、有界加载队列、每帧工作/ collider 上限、硬内存账本、版本化网络快照、延迟对账、检查点、服务器历史和 P99 统计。
- `crates/rapier3d/tests/streaming_network_sync.rs`：使用真实 `rapier3d::PhysicsWorld` 驱动静态分块、动态球角色、并发加载、网络包、接触状态、`bincode` 世界快照恢复和两小时逻辑时长。
- `src/lib.rs`：注册 `streaming_sync` 模块。

## 需求映射

| 要求 | 验证 | 结果 |
| --- | --- | --- |
| 加载与同步并发时位置和碰撞一致 | `concurrent_streaming_and_sync_keep_position_and_contacts_consistent` | 通过；12 个活动分块，球始终在接触带 `y=[0.249931, 0.255266]`，最终存在 contact manifold，`quarantine` 为空，已接受位置序列无回退；未来碰撞版本快照先 `Deferred`，版本追平后接受 |
| 加载期 P99 ≤ 基线 1.3 倍 | 同一测试设置 `STREAMING_SYNC_STRICT_TIMING=1`；另有 `p99_gate_detects_blocking_loading_spike` | 严格断言通过；归档报告最近一次 `ratio=0.6144`，此前一次为 `1.0556`；每帧工作单元最大 64，超过预算次数 0；确定性测试证明阻塞尖峰会被门禁识别 |
| 断线重连后状态可恢复 | `reconnect_restores_rapier_world_and_catch_up_snapshots`（`serde-serialize`） | 通过；`PhysicsWorld` 序列化/反序列化后玩家位姿逐值一致，协调器恢复 5 个分块和后端句柄，服务器历史补发 10 个快照并全部接受，恢复后 60 步仍有接触且无隔离体 |
| 内存峰值不超过预算 | `MemoryAccountant`、预算拒绝/淘汰单测和集成报告 | 测试显式预算 16 MiB；协调器记账峰值 4472 字节，`memory_passed=true`；超预算返回 `BudgetExceeded`，淘汰最旧分块后可继续入队 |
| 连续两小时无位置漂移 | `two_hour_fixed_step_integration_has_no_meter_drift` 与 `two_hour_network_session_has_no_sequence_drift` | 432000 个 60 Hz 固定步的 f64 积分最大误差 `<1e-6`；432000 tick、7200 次秒级同步的序列测试全部接受且误差为 0 |

## 复现命令

```bash
artifacts/verify/run-checks.sh
```

关键日志保存在 `artifacts/verify/logs/`，机器可读结果为：

- `artifacts/verify/streaming-network-sync.json`
- `artifacts/verify/streaming-reconnect-sync.json`

说明：集成测试中的墙钟 P99 来自小型确定性场景，用于验证接线和门禁；上线前应在真实大世界、目标 CPU 和资产负载下用 `StreamingConfig` 的帧工作上限与 `evaluate_p99` 重新标定预算。
