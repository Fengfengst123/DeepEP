# EP32 双机 Decode MegaMoE 上机交接 Prompt

你负责在用户分配的两台 UBX 服务器上跑通 DeepEP 的 EP32 双机 Decode MegaMoE，验证正确性并取得可复现的性能基线。先完成基线和瓶颈定位。用户后续指定某个候选时，再进入实现和 A/B。

## 起点与现场信息

- 上游是 `lueelu/DeepEP` 的 `feat/roce-support`，算子基线为 `896f815cf26f2ae9fca6b73208c93ee27e38c902`。记录现场 checkout 的 HEAD，并用 `git diff 896f815 HEAD --stat` 核对交接分支的差异。
- 目标是两台 UBX 各 16 张 Ascend NPU，EP rank 按主机连续排列。每机 4 个 4 卡 Mesh 组，组间 UBSW。算子通过 rank⊕16 的同位网关做跨机 RoCE。现场核对 rank、物理 device、Mesh 组和 RoCE 地址，不把 rank 编号当成物理拓扑证明。
- 向用户取得现场缺项，包括两台机器的入口、可用环境、共享或同步结果的目录、选用的主节点地址和端口。有已验证部署方式就沿用。命令和归档日志里使用脱敏值。
- 记录两机驱动、固件、CANN、Python、torch/torch_npu、wheel 校验和、实际加载的扩展和 SHMEM 库路径，以及 SGID 和 PI 模式。源码要求以 `dependencies.lock.json` 为准。两机使用同一份已验证的 wheel 和 SDK。使用独立实验环境。
- 若用户有真实模型，收集 H/I/K、每卡物理专家槽数、shared 权重类型、实际每卡 B 的分布、输入是否已量化和 AIC/AIV 数。典型 DSV 专用档为 H5120/I2304/K6、Routed FP4 每卡 12 或 13 个、原生 FP8 shared 1 个、BF16 输入、28 AIC/56 AIV、B 为 24/48/96/120/144。

## 先跑通 BS96

1. 按 [EP32 双机说明](../experiments/megamoe/README.md#双机-ep32-decode) 和 [构建文档](../docs/build.md) 核对环境。用 HNS_1825 构建并安装 timer-off wheel。挂载已有 CATLASS 时核对锁定 revision。使用仓内 CATLASS 时按需初始化对应子模块。SGID 按现场实际值，沿用 SDK manifest 的 PI 模式。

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
   "${launch[@]}" "$script" perf --input bf16 --bs 96 --experts 416 --out "$CASE/perf"
   ```

   上面第一条 Python 命令只在生成 golden 的节点执行一次。每次双机启动都保留两端的 stdout、stderr 和退出状态。使用现场监督方式收齐两端结果后再开始下一轮。

3. 从所有 rank 的 `plan.json` 确认协议 5、Dispatch 8 个 QP、配置的 Combine QP 24、有效 wave 5、`bf16_decode_active=true`。注意扩展报告的 24 是配置值，通用档在 28 AIC 上的活动 Combine owner 为 16。核对全量输出对 CPU golden 的结果和专家计数。随后以独立 `eager` 结果为参考跑 `replay --reference`，验收全 32 rank 的摘要和交替调用。
4. 从 `fixed_perf.json` 的 `all_32x30_us` 逐轮取 32 rank 最大值，给出 p50/p95、样本数和采用的轮次范围。报告单独保留最慢 rank 和波动。后续同条件 A/B 按 A/B/B/A 运行。BS96 基线稳定后，覆盖 BS24、144 和 BF16 通用档 BS128。该脚本的 `perf` 只接受 BF16，BS256 可用 `stress` 做功能覆盖，若需性能数据则用同一 EP32 入口另行采集。

## 定位瓶颈

另建一份 timer-on wheel 做诊断。设备打点结果与 timer-off 的正式性能分开。当前上游 timer 能定位阶段和 tile，逐 QP、逐 token 的归因若缺少观测，只记录仍缺哪些证据。

| 观察区间 | 找什么 | 对应候选 |
| --- | --- | --- |
| 量化结束 → 路由计数表 ready → 首个 routed GMM1 tile 启动 | 等量化屏障、计数表还是远端实际落料 | 提前 lane PUT、分散计数、按实际 GM 读源并行推进 Mesh 和 UBSW。跨机 token 的机内读源是配对网关。 |
| 最后一条远端专家行齐备 → partial PUT | 末行本身到得晚，还是已齐 token 排队 | 前者查 EPLB 和专家摆放，依据每卡物理专家计数及源 rank→物理专家路由；后者查 AIV1 优先级、重复探包和 UB 切换。 |
| partial PUT → 对应 QP commit → 最后一行输出 | 网卡传输、同 QP 慢 token、Unpermute 或 shared GMM2 | 在同一调度中分别比较 Dispatch lane 和 Combine owner 数，观察首/末包、归约尾部、输出核数量和最终输出。 |

记录实际的流量矩阵。当前 Dispatch 固定发送所有 token 的 FP8/E8M0 激活记录，专家摆放能改变 Combine 回程与机内流量。按路由减少 Dispatch 数据需要单独验证。

## 数值和同步约束

- Routed 激活在 Dispatch 为 FP8 E4M3 + E8M0。GMM2 产生 BF16 专家行。网关元数据和所有本 token 的远端专家行齐备后，按原 Top-K 槽位顺序做 FP32 乘权和累加。回源卡的是已加权的 FP32 部分和。源卡再与本机贡献和 shared 结果合并，最终转 BF16。
- 固定输入、路由和摆放时，现有分层归约顺序固定。若验收要求等同全局 Top-K 逐项 FP32 累加，先确认参考实现和容差。分层会改变浮点分组，跨主机的 EPLB 摆放变化也可能改变结果。算术反例为本机 `[1e8,0,0]`、远端 `[-1e8,1,1]`。逐项累加为 2，分层为 0。这是算术反例，尚无上机复现。
- 若后续测试调度候选，核对 512 B 包尾序号、同 QP 的有序发布、closure、`Quiet` 和 buffer 生命周期。先过逐位对照和 graph replay，再对比性能。

## 回传给用户

给出实际运行命令、两节点环境、调度分支、正确性结果、全 32 rank 性能样本及结果目录。若出现卡死或错误，记录最早出错的 rank、阶段和日志，并说明现场已经确认到哪里。按证据给出第一项值得验证的优化，以及什么现象会推翻它。用于后续分析的技能可选 `hccl-hcomm-optimize`。
