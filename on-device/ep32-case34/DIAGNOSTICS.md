# EP32 核内诊断与结果记录

先运行 [README](README.md) 的 A 和单项变体。正式 ABBA 全部使用 timer-off wheel。下面的细分观测点用独立 timer-on 运行。一张卡内用同一个设备时钟计算阶段间隔。跨卡用 `(epoch, source/gateway rank, token, lane)` 连同一次发送和接收。

## 直接从已有 timer 取数

先对每个 case 跑 A 的 BS128/256，再用同样设置跑通过逐位核验的候选。case4 的 G 则使用 BS8。每一块加 `--timer-ranks 0,8,16,24`，随后用正式采集中的慢 rank 补采。至少以不同 run ID 独立采三块。每块每个 BS 只将最后一次设备调用的数据保存到以下位置。

```text
<run-id>/node0/timer/bs_256/timer/rank_0_npu_time.bin
<run-id>/node1/timer/bs_256/timer/rank_16_npu_time.bin
```

本机有实验 wheel 的 Python 时，可逐节点解码。原始 bin 和输出 JSON 一并保存。

```bash
RUN="$WORK/runs/case3-route-timer-a1"
DECODER="$WORK/venv/A-on/bin/python"
"$DECODER" -I -m deep_ep_experimental.megamoe.timer \
  "$RUN/node0/timer/bs_256/timer" --ranks 0,8 --include-wait
"$DECODER" -I -m deep_ep_experimental.megamoe.timer \
  "$RUN/node1/timer/bs_256/timer" --ranks 16,24 --include-wait
```

先读 `AIV_ROUTE_MASK`、首个 `AIV_DISPATCH`、GMM1/GMM2、`AIV_EXPORT_SYNC` 和 `AIV_FINAL_CROSS_RANK_WAIT`，再看慢核的 WAIT。核对候选路径是否命中，以及它控制的消费者是否提前。

| 版本 | 首轮命中检查 |
|---|---|
| V | timer-on worker 日志的 `EP32 V plan` 中，`status=1` 表示命中批量路径，2/3/4 分别是批容量、接收槽和 UB 边界回退。保留 `items_per_batch` 和 `cycles`。 |
| R | 对齐同一 rank、epoch、BS 的 `EP32 R leader` 和 `EP32 R owner`。前者须有 `bypass=1`，后者是 lane 0 的初始化和第一次 drain。在两个 case 的 BS256 balanced 预期 `owned=8`、`expected_rows=sent_rows=64`。 |
| W | `EP32 W metadata` 统计物理 g0 AIV1 的 `metadata_copies`、`rows` 和 `batched_slices`。在 BS256 balanced 预期 `batched_slices>0` 且 `metadata_copies<rows`。该行日志覆盖一个工位。 |
| G | case4 BF16 BS8 的 `plan.json` 记录 `effective_wave=7`，配对 A 为 5。 |

```bash
RUN="$WORK/runs/替换为候选的timer-run-id"
grep -hE 'EP32 (V plan|R leader|R owner|W metadata)' "$RUN"/node{0,1}/launch.log
```

保留原日志。日志每个采样 rank 每调用可出现一次对应记录，原始 timer bin 保留末次调用，分析时按 epoch 对齐。

## 既有 timer 分不清时的补点

以下是补丁落点和伪代码。以 `2a8d38c1` 起步，对实际产生了疑问的一条路径补点。保留采样 rank 的旧 timer 与原始 profiler。timer 样本使用有上限的固定记录，每核结束时一次写出，每次采样只取少量目标行。只对 `timer_.Enabled()` 的所选调用记录。可先用已有 `AscendC::GetSystemCycle()` / `AscendC::printf` 检查单次状态，多个事件则先写局部计数或专用诊断槽，出热循环后打印。记录溢出数。验证新测点的原版开销再解释微秒差。

```text
begin_trace_if(timer_enabled_for_this_rank, target_bs, target_epoch)
on_transition(event, fields):
    record = {epoch, rank, g, sub, expert_or_na, row_or_token_or_na,
              qp_or_na, event, GetSystemCycle()}
    if used < capacity: append_local(record)
    else: dropped += 1
flush_once_at_safe_stage_boundary(used, dropped)
```

| 对照 | 同一次调用要记录的顺序 | 改动生效的证据 |
|---|---|---|
| A / V / R 前端 | `GatherAndPostHierarchicalDispatch` 中 g1 AIV0 的本机 relay 结束 → 本轮 RoCE marker acquire → `MetaReady` → plan 起止 → 每核远端 relay 退役 → input barrier → 首 Dispatch → 首 GMM1 | 对 A/V 另采一轮 compact plan 的有效字，核对 count、每 token mask 和升序列表。R leader 的 plan 分支跳过，见 owner 初始化记录。 |
| R 尾部 | `InitializeHierarchicalReducedCombine` 首次进入和退出 → 实际处理 lane 区间、有效 token 数、`expectedRows`、初始 mask → 最后一条所需行 ready → 最后 PUT → commit / Quiet | 同一源 token 恰有一个 owner。把 16 个 owner 的记录合并后，逐 token 对照 A 的 mask、覆盖和顺序。保留每 lane 有效 token 数分布及空 lane commit。 |
| W 写回 | `TryRunReadyCombine` 的 GMM2 slice ready → `CrossExpertCombinePipeline::IssueSlice` 的 owned.count、metadata MTE2 提交/依赖满足 → 行 MTE3 提交/退役 → 网关首次确认相同 token/slot → `AIV_EXPORT_SYNC` 最晚进入的核 | 每核累计 metadata DMA 次数、批次数和实际批行数。R/W、V/W 独立重新采样。若 DMA 下降但关键行没提前，把结论记为局部改善。 |
| G 或更晚的权重实验 | 每个 wave 的有效专家、M-group 及 N tile → Dispatch A/scale ready → W1/W2 B-ready → AIC 实际开工 → SwiGLU → GMM2 → 末行 FIX | 统计波尾空闲和每个慢工位的 A-ready/B-ready 等待。若首波变长，量首个 GMM2 推迟和最终 kernel 完成。 |
| 网关及链路 | `GatewayCombinePacketReadyMask` 首末所需 ready → `ReduceAndPostHierarchicalToken` 归约起止和 PUT bytes → commit/Quiet → 源卡输出完成 | 用每对同位网关的真实字节数和独立测得的带宽估计链路服务量，关联末 token 的实际门槛。 |

源码路径与更详细的伪代码见 [Dispatch 候选](DISPATCH_FOLLOWUPS.md) 和 [Combine 候选](COMBINE_FOLLOWUPS.md)。

## 正确性压力用例

- 两个 case 先做 BF16 balanced，之后做 `--routing random-balanced`。用原 CPU quantization-aware golden 和同输入逐位对照，另检查 32 rank 专家计数。random-balanced 的 Golden 单独生成。必要时补 FP8 回归。
- balanced 在 BS128/256 每个源 rank 都有纯本机 token 与纯远端 token。随机均衡补混合 token 和多个 Top-K 槽落到同一目的 rank。提取实际 ID 验证覆盖，不能只用路由模式的名字当证据。
- 整轮全本机、全远端可在独立 correctness/diagnostic 构建里加确定性路由 fixture。将下面的分支加入基线 `benchmark.inputs` 的路由分支末尾，同时给 `benchmark.py`、`golden.py`、`run_case.py`、`check_accuracy.py` 的 CLI 加这两个选择，并在 `golden.contract` 的路由名单同步加入。A/B 都使用同一份 fixture。继续沿用原权重生成和归一化逻辑。用新 Golden 目录，验收性能仍用归档的 balanced。

```python
elif routing in ("all-local", "all-remote"):
    per_rank = model["num_experts"] // world
    ranks_on_host = world // 2
    target_host = rank // ranks_on_host ^ int(routing == "all-remote")
    row = np.arange(bs, dtype=np.int64)[:, None]
    slot = np.arange(model["num_topk"], dtype=np.int64)[None, :]
    dst = (rank % ranks_on_host + row * model["num_topk"] + slot) % ranks_on_host
    ids = (target_host * ranks_on_host + dst) * per_rank + (row + rank // ranks_on_host) % per_rank
```

- 连续调用、变 BS 和 ACLGraph 分别覆盖。主脚本的 graph 在同一 shape 交替两套输入和路由。变 BS 在同一 arena 内至少覆盖 B 的门限两侧，用 `--bs 128 8 256` 可跑大→小→大。跨机和分段版本额外加当前 epoch 尾包迟到、上一轮槽残留和原 QP commit 的验证。
- 确定性以 A 的原有分层 FP32 归约和最终 BF16 字节为准。保持机内各槽顺序、本机与对端分组和最终舍入点。平坦 Top-K 运算继续用 CPU golden 的精度阈值作比较。

## 每个 case / BS 交付一行

| case / BS | 变体 / 三套 run ID | A p50/p95 µs | B p50/p95 µs | 较差方向比值的跨组中位 | 最慢 rank / 核 | 原等待 → 生产者完成 → 消费者放行 → kernel end | 逐位 / Golden / graph | 两端平台 ERROR | 距 0.5 倍目标 µs |
|---|---|---|---|---|---|---|---|---|---|
| 现场填 | | | | | | | | | |

另外保存机制原始样本、失败日志、路由命中比例、物理 rank 映射、CANN/驱动/固件和 wheel/JIT 身份。若 V、R 都只改善前端但总体无变化，附同一轮新的末端等待。若 W/G 的目标路径未命中，先修或复查门控，再用新 run ID 采集。
