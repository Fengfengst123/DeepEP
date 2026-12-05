# EP32 双机 Decode MegaMoE 上机交接 Prompt

你负责在用户分配的两台 UBX 服务器上跑通 DeepEP 的 EP32 双机 Decode MegaMoE，验证正确性、取得可复现的性能基线并定位瓶颈。首轮使用现有算子和测试入口。完成基线后，按实测证据给出优化优先级与验证方案。

## 起点与现场信息

- 从 `Fengfengst123/DeepEP` 的 `ep32-on-device-baseline` 分支开始。上游是 `lueelu/DeepEP` 的 `feat/roce-support`，算子基线为 `896f815cf26f2ae9fca6b73208c93ee27e38c902`。记录现场 checkout 的 HEAD，用 `git diff 896f815 HEAD --stat` 核对差异，并记录 JIT 首次编译和缓存状态。
- 目标是两台 UBX 各 16 张 Ascend NPU，EP rank 按主机连续排列。每机 4 个 4 卡 Mesh 组，组间 UBSW。算子通过 rank⊕16 的同位网关做跨机 RoCE。现场核对 rank、物理 device、Mesh 组和 RoCE 地址，不把 rank 编号当成物理拓扑证明。
- 向用户取得现场缺项，包括两台机器的入口、可用环境、共享或同步结果的目录、选用的主节点地址和端口。有已验证部署方式就沿用。命令和归档日志里使用脱敏值。
- 记录两机驱动、固件、CANN、Python、torch/torch_npu、wheel 校验和、实际加载的扩展和 SHMEM 库路径，以及 SGID 和 PI 模式。源码要求以 `dependencies.lock.json` 为准。两机使用同一份已验证的 wheel 和 SDK。使用独立实验环境。

## P0 核对 M13 和 M15 的调度入口

从实际启动配置或调用处确认 M13 和 M15 各自对应的模型、配置与调用入口。为每个实际测试用例记录 H/I/K、每 rank 物理专家槽数（区分有效专家和 padding）、shared 专家数量和权重类型、实际每 rank B、输入和 scale、AIC/AIV、EP/每机 rank、W4A8 及 Combine 模式。尚未拿到的值标为待确认，合成 BS96 基线可并行推进。

按 [shape 和调度谓词](../experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp) 核对 `IsDsvSharedCombineShape`、`SupportsBf16Decode`、`UseBf16Decode`，从[现场计划](../experiments/megamoe/csrc_ep32/forward.cpp)记录 `bf16_decode_active`。当前专用档要求 H5120、I2304（`hiddenDim=4608`）、K6、每 rank 12 或 13 个 routed FP4 专家、1 个原生 FP8 shared、BF16 输入、28 AIC/56 AIV、实际 B 为 24/48/96/120/144，并满足分层 RoCE、W4A8、无 Combine 量化、无 Top-K 权重预取等条件。任一条件失配时记下第一个失配项，并为其通用路径建立性能基线。Shape 扩展的优先级由真实负载覆盖率、通用档耗时和正确性验证决定。合成用例的快路径收益只归属于该用例。

## 先跑通 BS96

1. 按 [EP32 双机说明](../experiments/megamoe/README.md#双机-ep32-decode) 和[构建文档](../docs/build.md)加载匹配的 CANN 与 Python 环境。用 HNS_1825 构建一份 timer-off wheel 并安装到两机。显式传入 `CATLASS_ROOT`，核对 `dependencies.lock.json` 中的 revision。使用仓内 CATLASS 时先运行 `git submodule update --init -- third-party/catlass`。SGID 按现场实际值，沿用 SDK manifest 的 PI 模式。有缓存 wheel 时先核对源码、构建开关和 SHA-256。

   ```bash
   CATLASS_ROOT="${CATLASS_ROOT:-$PWD/third-party/catlass}" \
     DEEPEP_MEGAMOE_TIMER=OFF \
     bash experiments/megamoe/scripts/build.sh --rdma-backend HNS_1825
   ```

2. 选一个两机可读写、每次运行独立的 `CASE` 目录。若存储各自独立，先同步 golden，再归集每 rank 的记录。用同一版本脚本、同一模型参数和同一输入。先在一台机器生成 golden，再在两边并发启动，`NODE_RANK` 分别取 0 和 1。`DEEPEP_SHMEM_ENDPOINT` 使用第 0 节点的数据网地址和独立于 torchrun 的空闲端口。历史 bank 可用时按 README 的 `--bank` 流程固定输入。

   ```bash
   script=experiments/megamoe/scripts/check_ep32_replay.py
   python "$script" golden --input bf16 --bs 96 --experts 416 --golden "$CASE/golden"

   export DEEPEP_SHMEM_ENDPOINT="tcp://${NODE0_DATA_ADDR}:${SHMEM_PORT}"
   launch=(torchrun --nnodes=2 --nproc-per-node=16
           --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
   "${launch[@]}" "$script" fixed --input bf16 --bs 96 --experts 416 \
     --golden "$CASE/golden" --out "$CASE/fixed"
   "${launch[@]}" "$script" eager --input bf16 --bs 96 --experts 416 \
     --golden "$CASE/golden" --out "$CASE/eager"
   "${launch[@]}" "$script" replay --input bf16 --bs 96 --experts 416 \
     --golden "$CASE/golden" --reference "$CASE/eager" --out "$CASE/replay"
   "${launch[@]}" "$script" perf --input bf16 --bs 96 --experts 416 --out "$CASE/perf"
   ```

   上面第一条 Python 命令只在生成 golden 的节点执行一次。每次双机启动都保留两端的 stdout、stderr 和退出状态。使用现场监督方式收齐两端结果后再开始下一轮。

3. 从所有 rank 的 `plan.json` 确认协议 5、Dispatch 8 个 QP、配置的 Combine QP 24、有效 wave 5、`bf16_decode_active=true`。通用档在 28 AIC 上的活动 Combine owner 为 16，扩展仍报告配置值 24。核对全 32 rank 的 CPU golden 容差、物理专家计数、160 轮 eager/replay 摘要和 8 轮交替调用。报告首个失败的 rank 和用例。
4. 从 `fixed_perf.json` 的 `all_32x30_us` 逐轮取 32 rank 最大值，给出 p50/p95、样本数和采用的轮次范围。报告单独保留最慢 rank 和波动。后续同条件 A/B 按 A/B/B/A 运行。BS96 基线稳定后，覆盖 BS24、144 和 BF16 通用档 BS128，再覆盖 M13、M15 的实际热点 BS。该脚本的 `perf` 只接受 BF16，BS256 可用 `stress` 做功能覆盖，若需性能数据则用同一 EP32 入口另行采集。

## 流水与关键依赖

- 输入端并行量化与准备路由元数据。HNS 路径先发送元数据，BF16 专用档量化屏障后 AIC 可启动 shared GMM1，路由计数和 Dispatch 同时推进。跨机 payload 由 8 个 lane 经同位网关发送。收端按 512 B 包尾的调用序号检查到达，目的专家把有效 token 行搬到 GMM1 的输入布局。
- 在专用档中，AIV0 接手 shared SwiGLU，AIV1 在 ready 的 routed SwiGLU、后续 Dispatch slice 与 Combine 工作之间按优先级切换。AIC/AIV0 执行 routed GMM wave，按 tile 的输入和激活就绪事件推进。Shared GMM2 可与 AIV1 的 Combine 收尾重叠。测量时沿具体 rank 和 tile 追踪依赖，核对谁实际让下一段等待。
- Routed 数据从 BF16 输入量化为 E4M3 激活和 E8M0 scale。W4A8 routed GMM1 后做 SwiGLU 和 MXFP8 再量化，GMM2 使用再量化的激活并输出 BF16 专家行。机内专家行、跨机 FP32 partial 和最终 BF16 输出分别记录字节数。对应入口在 [Wave 调度](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp)、[网关规约](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp)与[源卡 Unpermute](../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_unpermute.hpp)。

## 定位瓶颈

另建一份 timer-on wheel 做诊断。使用同一双机 `launch` 以及两机共享的新输出目录。以下命令选取本机 Mesh 内、同机跨组和跨机网关对应的代表 rank。最终根据实际映射和最慢 rank 调整。`benchmark` 使用独立合成输入，需记录输入身份和实际调度。与 replay 相同输入的 trace 需要在实际模型或固定用例上通过 `allocate_timer()` 单独采集。正式延迟仍使用 timer-off 采样。设备 timer 能定位阶段和 tile，缺少逐 QP、逐 token 证据时记录待补事件。

```bash
"${launch[@]}" --module deep_ep_experimental.megamoe.benchmark \
  --config ep32_bs96 --bs-values 96 --mode accuracy --input bf16 \
  --timer --timer-ranks 0,1,4,16,17,20 --output-dir "$CASE/timer"
python -m deep_ep_experimental.megamoe.timer "$CASE/timer/bs_96/timer" \
  --ranks 0,1,4,16,17,20
```

| 观察区间 | 找什么 | 对应候选 |
| --- | --- | --- |
| 量化结束 → 路由计数表 ready → 首个 routed GMM1 tile 启动 | 等量化屏障、计数表还是远端实际落料 | 提前 lane PUT、分散计数、按实际 GM 读源并行推进 Mesh 和 UBSW。跨机 token 的机内读源是配对网关。 |
| 最后一条远端专家行齐备 → partial PUT | 末行本身到得晚，还是已齐 token 排队 | 前者查 EPLB 和专家摆放，后者查 AIV1 优先级、重复探包和 UB 切换。 |
| partial PUT → 对应 QP commit → 最后一行输出 | 网卡传输、同 QP 慢 token、Unpermute 或 shared GMM2 | 将 Dispatch lane 和 Combine owner 数纳入后续单因素 A/B。采集各 QP 负载、就绪到发送、commit 到输出和最慢 rank 耗时。 |

- **EPLB / 专家摆放**。用 `cumulative_local_expert_recv_stats` 诊断每 rank 物理槽的计数增量，采集阶段与正式计时分开。结合源 rank 到物理专家的路由，记录每专家和每 rank 的 p95/p99、最大值、跨机 token 比例及每 token 远端专家数。当前 Dispatch 固定传所有 token 的 FP8/E8M0 激活记录，摆放首先影响 GMM 工作量、机内搬运和 Combine 回程。固定逻辑路由与权重对比摆放候选，并核对分层归约变化。
- **Mesh / UBSW 并行**。现有 Dispatch 按源 rank 的 prefix 切段。将实际 GM 读源映射到目的专家卡，区分本卡、同 Mesh 和跨 Mesh 的 UBSW。远端 token 机内读源是目的主机上的配对网关。采集每类行数、字节数及首个和最后一个 GMM1 tile 就绪时间。若 UBSW 传输与 Mesh 搬运存在可覆盖的等待，再验证同一 tile 的两类拷贝能否交错推进，保持目标行布局与发布条件。

## 数值和同步约束

- 远端专家先把 BF16 行写入对端同位网关的 GM。网关等该 token 所需的远端 BF16 行齐备，再按 Top-K 槽顺序以 GM → UB 双缓冲读行，做 FP32 乘权和累加。不同 token 可独立推进。每个 token 的 FP32 部分和写回网关 GM，经对应 QP 发到源卡 GM。源卡按 Top-K 槽顺序归约本机回写的 BF16 行，再加已乘权的远端 FP32 部分和及 shared 结果，最后转 BF16。
- 固定输入、路由和摆放时，现有分层归约顺序固定。若验收要求等同全局 Top-K 逐项 FP32 累加，先确认参考实现和容差。分层会改变浮点分组，跨主机的 EPLB 摆放变化也可能改变结果。算术反例为本机 `[1e8,0,0]`、远端 `[-1e8,1,1]`。逐项累加为 2，分层为 0。这是算术反例，尚无上机复现。
- 若后续测试调度候选，核对 512 B 包尾序号、同 QP 的有序发布、closure、`Quiet` 和 buffer 生命周期。先过逐位对照和 graph replay，再对比性能。

## 回传给用户

给出实际运行命令、两节点环境、M13/M15 的真实 shape 和路径、正确性结果、全 32 rank 性能样本及结果目录。若出现卡死或错误，记录最早出错的 rank、阶段和日志。按证据排列候选，对每项写明关键路径、验证指标和会推翻假设的现象。现场地址、凭据、模型权重、真实路由数据及原始日志保存在授权目录。

## 建议技能

现场 agent 如有 `ubx-topology` 可用于核对拓扑。基线完成后可用 `hccl-hcomm-optimize` 组织通信瓶颈归因和 A/B。
