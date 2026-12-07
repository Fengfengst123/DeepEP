# MegaMoE EP32 BS96 优化复核与上机任务书

## 当前结论

适用范围是两机 32 rank、BF16 BS96、H5120、I2304、416 个 routed FP4 专家、Top-K6、native FP8 shared、28 AIC / 56 AIV 的合成 balanced 用例。现场走 BF16 decode 专用路径，Dispatch 8 QP、Combine 24 QP、Combine protocol 5。原版源码为 `2a8d38c`，12 月 6 日设备 timer 归档为 `3ed1845`，12 月 7 日 CANN profiler 归档为 `20ed20c`。候选收益以现场对照试验为准。 [12 月 6 日运行基线](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_CURRENT_PERFORMANCE_20261206.md) · [12 月 7 日原始归档](https://github.com/Fengfengst123/DeepEP/tree/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source)

| 复核项 | 结果 | 含义 |
| --- | ---: | --- |
| CASE05 的 960 个 timer-off 样本 | p50 **304.578 µs**，p95 **313.315 µs**，CV **1.240%** | 每 rank 各 30 轮，先按轮取全 32 rank 最大值，主指标取第 16–30 轮。完整 30 轮 p50/p95 为 305.326/315.436 µs，首轮 1981.618 µs |
| 96 份 rank/repeat 诊断 trace | 28 AIC 首次 GMM1 等待的交集 p50 **21.856 µs**，范围 **15.323–29.178 µs** | 96 份均有共同等待。AIC 在等专家输入行落地，AIV 与链路可以同时工作 |
| 每份 trace 最后完成 routed GMM 的 AIC | 末波 GMM2 等激活累计 p50 **14.229 µs**；前两波分别 **1.146 / 0.744 µs** | 每份 trace 选一个 AIC。首等待与末等待分属不同统计对象，收益不能相加 |
| Wave 策略试验 | A1/B1/B2/A2 尾部 p50 为 **307.584 / 305.898 / 307.785 / 307.286 µs** | AB 提升 **0.55%**，回切 BA 的 B 相对 A 慢 **0.16%**。只有 A1 严格审计通过；B1 复测、B2、A2 分别有 **8 / 10 / 10** 条平台 ERROR |

Wave7 的 fixed golden 通过了 32 rank。补丁只改了 host tiling，但同时改动有效分波和后续 GMM2 的反向起始核映射。基线 **5/6/2** 有 trace，候选 **7/6** 由现场 plan 和源码推得。现有试验无法给两个变化单独归因，也不足以证明 wave7 提速或导致平台报错。**保留 wave5，暂停扫 wave 和 QP。** 把首个正式样本的高延迟作为独立指标保留，原因待查。 [原始基线 CSV](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_CURRENT_PERFORMANCE_20261206.csv) · [ABBA 原始 CSV](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_OPTIMIZATION_ABBA_20261206.csv) · [诊断报告与失败上下文](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_BOTTLENECK_ANALYSIS_20261206.md) · [Wave 策略实现](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L785-L812)

## 12 月 7 日原始 profiling 交叉复核

Codex 和 GLM-5.3 各自从压缩包的原始 CSV、trace 和 12 月 6 日设备事件复算，再对照源码与提交里的已有结论。每组每 rank 有 30 个 `mega_moe_jit`，按本地发射顺序对齐，逐轮取 32 rank 最大 `Duration`，对第 16–30 轮取线性插值分位。

| 捕获组 | p50（µs） | p95（µs） |
| --- | ---: | ---: |
| `original_perf` | 304.567 | 312.489 |
| `diagnostic_off` | 309.122 | 312.733 |
| `diagnostic_span` | 319.244 | 323.729 |
| `diagnostic_causal` | 333.870 | 337.181 |

诊断版 `span`、`causal` 的 p50 分别比同版 `off` 高 **10.122 µs（3.27%）**、**24.748 µs（8.01%）**，AIC 和 AIV 的标量管线计时也增加。三模式顺序采集。原版与诊断版的 extension 和 JIT 散列不同，平台审计分别记录 **12** 和 **14** 条错误。需要用同一诊断构建交替切模式量插桩扰动，单段等待沿用其原始读数。 [原版审计](https://github.com/Fengfengst123/DeepEP/blob/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source/provenance/perf_audit.json) · [诊断审计](https://github.com/Fengfengst123/DeepEP/blob/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source/provenance/fixed_audit.json)

原版后 15 轮的整 kernel 管线占比均值为 **AIC MAC 31.5%**、**AIV Vector 16.5% / MTE2 44.3% / MTE3 26.7%**。管线会重叠。导出的 `cube_utilization` 约 **87.7%**，复算对应 `100 × aic_total_cycles / (28 × 1650 cycles/µs × Duration)`。这些字段描述聚合周期，某一段是否由 AIV0 展开权重、AIV1 搬运、Cube 消费或链路限制，需要对应工位和时间窗的证据。 [原始 profiler](https://github.com/Fengfengst123/DeepEP/tree/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source/raw) · [CANN 字段口径](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/devaids/Profiling/atlasprofiling_16_0067.html)

旧 trace 的两项等待中位数 **21.856 µs** 和 **14.229 µs** 均可复现。12 月 7 日的四包提供整 kernel PMU 与算子时间线。设备因果 timer 的审计登记了 96 份，具体文件待从现场归档取回。旧 wave7 性能块仅 A1 通过平台审计，使用原 B1 与使用 B1 复测的 p95 变化方向相反。首个 A/B 候选取决于哪条依赖实际推迟慢 rank 的完成。 [旧设备事件](../benchmarks/results/mega32/ep32-bs96-20261206/decoded_timer_events.tar.gz) · [各轮原始审计](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_OPTIMIZATION_ARTIFACTS_20261206)

## 一张卡上的因果链

1. **先准备本卡输入。** AIV 并行做 BF16→FP8 + scale，写本机可读的量化行和跨机包。早期发送的路由元数据告诉接收方去哪里找行。量化与包写入完成的混合屏障同时放行本卡 AIC 的 Shared GMM1，以及 8 个 AIV1 的跨机 payload 提交。此后 Shared GMM1 可以和路由、计数及传输重叠。
2. **AIV1 让 Routed GMM1 的数据就位。** 本机源行由专家卡 AIV1 直接读；跨机源行先由源卡写到对端同位网关，专家卡 AIV1 查包尾轮次，再从网关读。AIV1 将 FP8/scale 与对应行信息写入专家 GM，当前 owner 的源行搬完并确认 MTE3 完成后发布行数。AIC 等当前 tile 的行数齐，配套权重就绪后做 GMM1。
3. **GMM1 和 GMM2 中间经过同工位 AIV1。** AIC 写 gate/up 输出并发布就绪。配对 AIV1 做 SwiGLU 与 FP8 再量化。GMM2 等当前 M 组依赖的全部激活块及 scale。AIV0 给 routed 准备权重，BF16 decode 还负责 Shared 激活；Shared GMM2 消费已准备好的 shared 激活并与 routed 收尾发生重叠。
4. **GMM2 结束不等于算子结束。** AIV1 写回 BF16 专家行。若是跨机 token，远端网关的 owner 等该 token 的远端专家行齐，按 Top-K 槽顺序做 FP32 加权部分和，再回传源网关。源卡等相应结果及 Shared 输出后写 BF16。命令完成、远端读取权和下一轮地址复用由现有 commit、closure、Quiet 保证。 [量化屏障与 Shared](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1158-L1288) · [Dispatch 行落地](../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L756-L815) · [GMM2 等待](../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp#L549-L574) · [网关归约](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L97-L218)

## P0　先把性能对照和路径身份立住

- 优先从 12 月 7 日 `causal_trace_seeded` 上机结果取回 **`node0-fixed.tgz`、`node1-fixed.tgz`**，或直接提取其中的设备 timer 原始文件。`fixed_audit.json` 登记了 **32 rank × 3 repeat**，每份覆盖 **84 个核角色、4263 条因果记录**，逐份已有 gzip SHA-256、完整性与逐位结果记录。交付时同时带上该构建的 `timer/causal.py`、`timer/protocol.py`、事件 schema、溢出或丢记录计数及解码命令。按外层包和逐份 timer 的散列校验，解码后检查本文四段依赖是否有对应事件。 [采集路径索引](https://github.com/Fengfengst123/DeepEP/blob/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source/CAPTURE_INDEX.json) · [设备 timer 审计及解析器身份](https://github.com/Fengfengst123/DeepEP/blob/20ed20c63300fd22801b668dee6521c3d60d156d/benchmarks/results/mega32/ep32-bs96-20261207-profiling-source/provenance/fixed_audit.json)
- 原版、本次诊断版和后续每个 B 分开用 worktree、wheel/venv 与 JIT cache。两机记录同一版的 source、wheel、已加载扩展和 JIT 散列、CANN/SHMEM 版本及设置。先用原版和原 Level1 口径复查平台审计。若 `DmsGetFaultEvent ret=87` 重现，保留同一时段两端 profiler、dsmi 和平台日志，先定位启动链路。可另做 profiler-off 诊断，分开归档。正式 ABBA 仍要求原口径和平台 ERROR=0。
- 实际模型 M13/M15 的配置尚未归档。并行收集每层 H/I、Top-K、每 rank 实际 BS、全部物理 routed 专家槽、shared 类型、输入类型、AIC/AIV、rank 布局与现场 plan。当前专用档要求 H=5120、内部 hiddenDim=4608、每 rank 12/13 个专家、K=6、1 个 native FP8 shared、BF16 未预量化输入、28 AIC 等条件，BS 枚举为 **24/48/96/120/144**。例如 BS128 就不命中该 BF16 专用档。若工作负载出档，先复测实际走的分支和基线，再决定扩表还是单独优化通用档。 [形状、分支和 owner 条件](../experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp#L165-L205)

## P1　定位首个 Routed GMM1 的最后一行

### 已知什么

- 从归档的 96 份解码 trace 选每份最早开始的 Routed GMM1，全部是 **本地专家槽 0**。该 tile 在此用例有 **45 行**。复算 benchmark 的路由公式，每个 rank 的首 tile 需要 **22 或 23 行远端输入**，覆盖 **全部 16 个远端源 rank**，而且每个接收 rank 都有需求落在发送 **lane 7**。因此，仅把本机行提前搬完、改成 Mesh 优先或更早发布已完成的那部分行，都不足以解除现有整 tile 阈值。某一条 RoCE 链路是否是最后到达者仍需测量。 [生成路由的公式](../experiments/megamoe/python/deep_ep_experimental/megamoe/benchmark.py#L120-L138) · [解码 trace](../benchmarks/results/mega32/ep32-bs96-20261206/decoded_timer_events.tar.gz)
- 每条 FP8 行按源码为 5120 B 数据 + 160 B scale，装进 11 个 512 B 包。全量 96 行是 **540,672 B**。如果 **25 GB/s 是每对同位卡的单向有效载荷速率**，串行发送这些字节需要约 **21.63 µs**。这是带宽模型，不含发包前准备、包到达后的 MTE 和协议工作，也没有包含多连接竞争。它与 21.856 µs 接近，不能据此给这段等待归因。如 25 GB/s 指单机合计或双向合计，要重算。 [包格式](../experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp#L342-L347) · [行字节数](../experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp#L499-L507) · [每 lane 提交实现](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L97-L116)

- 这个 BS96 的专家卡使用 28 个 AIV1 搬专家输入，8 个 QP 只描述跨机发送侧。源码的 14 worker 限制是另一档 shape。BS96 走小 batch 连续 source-rank 段，未走大 batch 的 peer interleave 分支。机内 fabric 实验要从当前连续分段的读入顺序入手。 [发送工位](../experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp#L153-L163) · [专家卡搬运分支](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L228-L258)

### 上机任务

1. **先定位是哪一步让最后一行迟到。** timer-on 以首波、特别是槽 0 为主。发送侧打点 `quant row/packet stores retired → lane ready → PUT issue`。专家/网关侧打点 `route/count ready → 首 tile 各来源行首次探测/首次就绪 → MTE2 pull → MTE3 retire → owner 贡献 → tile 累计达阈值`。逐份记录最后一行的 source rank、token 行、gateway、lane、专家行序号和 fabric。对照本机、机内跨组、跨机网关三类路径。跨 rank 用逻辑 ID 连接事件，每段时间差只在同 rank 求；有经校验的时钟对齐再测单向链路时延。把观察到的首次就绪标为上界，携带最后一次未就绪的探测时间。
2. **优先验证一个依赖改动。** 如果首 tile 所需的 lane 在现有混合屏障前已有可观的就绪窗口，做单因素的**分 lane 写入完成即发**。保留当前混合屏障对 Shared、路由和后续读者的保护，提前执行的只限 payload PUT。现有 quant owner 按 56 个 AIV 切行，发送 owner 按 8 个连续行段切。近端写入完成必须覆盖该 lane 的所有行及包尾。打点验证发布位置在 MTE3 完成之后，证明 sender 先发布自己的量化贡献再等待其它 owner，当前 epoch 已可见，上一轮复用条件已经满足，QP 与 UB/event 仍有唯一所有者。保持原行序、每 lane 的 QP 内顺序和接收端探测协议。额外原子计数、轮询、第二道屏障前的路由延误一并计入。首 tile 或 kernel 端到端未前移时，回查是否换成路由计数晚或链路拥塞，再决定是否继续。
3. **按实测分流。** 如果接收端观察到包早已就绪但拉取/发布晚，先保留行布局与完整行阈值，尝试在同一 owner 内调整已就绪搬运顺序或减少最后一批的 retire→publish 间隔。若证据指向某个 Mesh/CLOS 路径，固定物理 rank 映射，按本机/同 Mesh/跨 Mesh 到网关分类，在相同字节数与 owner 数下试 fabric 感知的拉取顺序。抓计数、拉取时间和慢 rank。若网络序列化为主且发送启动已经紧凑，转向按需发送。UB 复用和核内事件按现有配对协议保留。 [AIV1 调度](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L196-L265) · [Deferred 轮询与写回](../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L618-L726) · [Ascend C 管线同步接口](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0181.html)

### 对现有方案的反证和备选

- **跳过无跨机需求的 FP8 行，比继续调 wave 更直接。** 此用例每源 rank 恰好 **36/96 行**没有对端专家，只有 **60 行**需要跨机。若有效速率按 25 GB/s，净 payload 可从 540,672 B 减到 337,920 B，理论少 **8.11 µs** 的字节服务时间。此量级单靠省字节低于基线约 **15.23 µs** 的 5% 验收目标，实际还要计入新开销。保持原 token 槽，直接跳洞会从 8 段变成 **20 段连续 PUT**，且 8 个 lane 里有 **4 个**当前固定槽尾是可跳过的行。现有 HNS 整 lane 快速探测会检查该槽尾。按需发送或“先发关键行”都必须保留能够证明整 lane 完成的有序标记，覆盖零目标行、空 lane 和回放。重排或跳过槽尾均不能让接收方提前承认旧数据。先做单 QP 等效字节数与 WQE 数微基准，再决定可否跨机 A/B。 [原槽尾认证](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L292-L333)
- **按小 M 片先算本机行**可以从依赖图上绕过第一批 RoCE 等待，但要引入新的 GMM1 M 片和 readiness 合同，并跟着重建 AIV1 epilogue、GMM2 和回写的任务边界。当前首专家只有 45 行，拆成 22/23 行会增加 tile/权重调度和激活任务，可能多做 Cube padding。只有 P1 证明跨机长尾且静态模型和实测 tile 测试同时支持时，才开独立实验。原 BS96 稳态 tile 窗口的全 AIC 无可见 tile 最长空档中位数已经只有 0.265 µs，改动要用总时长验收。 [首 tile 与等待](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_BOTTLENECK_ANALYSIS_20261206.md) · [GMM1 按行就绪计数](../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp#L36-L49)

## P2　把末波最后一块激活拆成生产、交接和消费

补做了归档 trace 的关联。每份取最后完成 routed GMM 的 AIC，选它在末波最长的 GMM2_WAIT，按 expert/M 组找到该组最后结束的 SwiGLU，按 N tile 和工位找到同一块的 GMM1。96 份均匹配到该组的 18 个 GMM1 / SwiGLU tile，得到下表。

| 一块激活的事件间隔 | 中位数 | 解释 |
| --- | ---: | --- |
| 匹配的 GMM1 tile 结束 → 同工位 AIV1 的 SwiGLU span 开始 | **6.311 µs** | 记录点之间的间隔，需拆出发布/可见、调度返回和真正 issue |
| 该 SwiGLU span 长度 | **1.688 µs** | 记录的是实现 span，包含数据路径和同步开销 |
| SwiGLU span 结束 → 所选 GMM2_WAIT 结束 | **0.769 µs** | 与 flag 唤醒相关的观测间隔，精确发布时刻需单独打点 |

关键的 **6.311 µs** 间隔内，**0/96** 份看到配对 AIV1 的 `AIV_DISPATCH` span 与之相交，也没有别的已记录 SwiGLU span。这里缺少 Combine drain/进度、未记录轮询、潜在的其他同步和精确的 flag 发布点。现有证据不支持先优化“末波 AIV1 等跨机 Dispatch 包”，也无法指认是 Combine 卡住。另一末波 M 组的最后一个 SwiGLU span 在 **0/96** 份中早于上述 GMM2_WAIT 开始，仅在 **22/96** 份里早于该 wait 结束；该 span 结束是激活就绪的近似观测，因此“只换 GMM2 执行顺序”证据偏弱。 [原始事件档](../benchmarks/results/mega32/ep32-bs96-20261206/decoded_timer_events.tar.gz) · [SwiGLU 优先和 Drain 顺序](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L498-L589)

1. **逐 tile 打点。** 记录 `GMM1 FIX 完成 → publish ready sequence → 配对 AIV1 首次观察 → Drain 进/出与 in-flight 槽数 → SwiGLU 起止与 direct UB/GM 选择 → 激活/scale store retire → counter add → GMM2 观察到齐`。再记 AIV1 执行的前一任务，包括 gateway hint 或归约。全程关联 invocation、rank、工位、expert、M 行段、N tile 和 readiness 序号。
2. **每次只动一个原因。** 当前 Drain 在空槽上会直接返回。只有 trace 证明各槽检查本身有成本，空 ring 快速判空才值得测。若真实等待来自有在途的 Drain，再考虑安排更早 retire 或隔离 UB/event，维持配对完成事件与 token 的非抢占归约边界。若 ready 到 issue 由不可抢占任务造成，缩小已证实的阻塞任务预算，只在原语完成处返回调度器。若主要是 AIC 把必需的 GMM1 N tile 出得晚，先用不同路由验证迟到 tile 是否稳定，再单独试调生产顺序，或根据真实 ready 分布单独比较后续 wave 的 GMM2 核映射。观测 publish、GMM2 结束、Combine 首末行和 kernel 结束是否一起前移。 [Combine ring 的空槽与 retire](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_pipeline.hpp#L48-L70)
3. **复核可行性。** 现有 direct UB 路径有 M≤64、N 固定、UB 布局和 credit 限制。新增 buffer 或更换 AIV 消费者前要证明 UB 高水位、FIX/向量同步事件、唯一生产/消费和回放安全。GMM2 继续等完整 K；提前抬 flag 或 K 分片加新累加顺序均不进入本阶段。 [GMM1 direct UB 判定与发布](../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp#L273-L295) · [激活块提交](../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp#L579-L598)

## P3　按实际尾部事件决定 Combine 和系统侧优化

- **尾核分两种。** 12 月 6 日的 96 份单 rank timer 里，最后结束的核有 **55 份**是 AIV1 Combine QP owner。它们在 `AIV_FINAL_CROSS_RANK_WAIT` 结束后还有 **21.495 µs**（p50），源码在该区间执行 `RoceFinishOutstanding` 和退出清理。其余 **41 份**由非 owner 结束，最后核的复合等待 p50 **31.767 µs**，`Unpermute` 本身 p50 **14.004 µs**，随后 **0.150 µs** 到 timer 结束。假定只提前 owner 的末端且其余核时间固定，旧 trace 中单 rank 的潜在缩短 p50 **0.546 µs**、max **7.236 µs**。按每个 repeat 取全 32 rank 最大 timer span，三次的缩短上界为 **2.431 / 0 / 2.331 µs**。若要让尾部优化有更大空间，沿依赖追到最后结果行、归约和 closure，检查能否连同输出一起前移。SwiGLU 前的片上 ring `Drain` 和这里的 QP `Quiet` 各自计时。 [旧设备事件](../benchmarks/results/mega32/ep32-bs96-20261206/decoded_timer_events.tar.gz) · [核内 ring 回收](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_pipeline.hpp#L48-L70) · [算子尾部](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1405-L1477)
- **先量晚在哪里，再谈 24 QP。** 单个有远端贡献的 token 回传 `5120 × 4 = 20,480 B` FP32 部分和。以本用例每 rank 60 个这样的 token，单对链路反向有 1,228,800 B，有效带宽 25 GB/s 时字节服务时间约 **49.15 µs**。这段传输可以跨 GMM2 和归约重叠，不能与 46.233 µs 的 timer 末段直接比较。需要记录最后一条 BF16 行到达、最后 token 归约、各 QP partial ready→PUT→commit、closure、Quiet 及 Shared GMM2 结束。当前 Quiet 已和其他 AIV 的 unpermute 重叠。若 partial 长时间排队，且 QP 队列而非 link 共享容量受到限制，才审计 owner/arena/commit 布局后比较 QP 数。若最后一条 BF16 行晚，回查 GMM2 与本机行写回。 [FP32 行回传](../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L153-L218) · [Closure、commit 与 Quiet](../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1372-L1462)
- **记录跨机归约关联顺序。** 现有确定性是固定布局下按既定顺序计算。远端先归约会改变全局 FP32 加法的括号，可能与全局 Top-K 从头逐项累加的参考值末位不同。本任务保持 BF16 专家行、远端 FP32 部分和、每侧 Top-K 槽顺序、Shared 合并次序和最终 BF16 格式。按到达顺序累加、降低跨机精度或变更专家摆放导致的数值影响需要各自验证。
- **EPLB 另开真实路由实验。** 目前 44/45 token 每专家、576 路由行每 rank 的 balanced 用例很难显示 EPLB 收益。通过 `cumulative_local_expert_recv_stats` 在相同观测窗口取差分，结合真实 Top-K 路由和 rank/host/Mesh 摆放，记录每层专家 token p50/p95/max、慢 rank、跨机 token 和跨 Mesh 行数。专家热度和网络切割同时看，避免把热门专家平均铺开后增加跨机流量。 [现有统计入口](../experiments/megamoe/README.md#L15-L37)

## 第一轮 profiling 交付：逐工位原始时间线

优先解码已采的 **32 rank × 3 次**，对照下面的依赖检查覆盖。缺失的阶段使用原 BF16 BS96 配置分窗口补采，轮询只记录未就绪到已就绪的边界。每次保留同一 kernel 调用中各物理工位配对的 **AIC、AIV0、AIV1** 原始事件，从输入准备覆盖到输出落地。每个关键任务记录数据**就绪、实际开工、完成**和等待对象。软件提交时间、硬件开始时间、完成被观察到的时间分别标记。

| 阶段 | 同一时间线要对上的事件 |
| --- | --- |
| **首波 Dispatch** | P1 的源侧包写完、lane 就绪、RoCE PUT，以及收侧最后一条必需行的首次探测就绪、MTE2 拉取、MTE3 落地和行计数发布。对齐 AIC 的 GMM1 输入等待退出 |
| **稳态权重与矩阵乘** | AIV0 读 FP4、Vector 展开、MTE3 写入 L1 并发权重就绪。记录 **AIC 的 A/scale 已齐后等 B-ready** 和 **AIV0 等 AIC 归还 L1 B 空槽**的起止及槽号，按 K 窗口对齐。同步导出可观测的 AIC MTE1/MTE2、Cube、FIX 活动 |
| **GMM1 → SwiGLU → GMM2** | 按 P2 关联同一块的 GMM1 完成与就绪发布、AIV1 首次看到信号、上一任务结束和在途写回 Drain、SwiGLU 与量化、激活及 scale 写完，以及 GMM2 等待退出。重点保留末波最晚就绪的激活块 |
| **Combine 和输出** | 记录 GMM2 结果行就绪、AIV1 写回提交与完成、网关归约、FP32 partial 的 PUT 和 commit。按 owner 和非 owner 分开记录 closure、`RoceFinishOutstanding` 起止与在途 WQE、Shared GMM2、`Unpermute` 和输出落地。在每轮最大 kernel Duration 的 rank 上检查最后完成者及另一支的时间余量 |

- **原始文件与对时。** 交付原始 profiler 导出、设备 timer buffer、解码后的事件表和复现命令。平台能导出逐核 Cube、Vector、MTE 硬件轨迹时一并保留。缺少轨迹时标记缺失的单元和区段，并标注软件事件是提交、同步返回或首次观察，硬件占用率留待验证。事件用 rank、invocation/epoch、物理工位、wave、expert/M/N/K 或 source token 关联。耗时在同 rank 的已验证时钟上计算，跨 rank 通过 token、lane/QP 和序号连接依赖。
- **分析交付。** 从 96 份 trace 中选慢 rank 的代表调用，给出首波最后一行、稳态权重双向等待和末波最后一块激活到 kernel 结束的时间线。逐段标明**正在算、正在搬、数据已就绪但在排队、还在等上游**及无法归因的空档。保留采样范围、丢失/溢出计数和插桩开销，轮询仅记录状态转折和等待区间。算子级 PipeUtilization 留作对照。

## 执行顺序与验收

1. **第一轮上机交付。** 取回并核验已采的 96 份逐工位 trace，同时跑通过审计的原版 timer-off 对照。先给出首波最后一行、末波最后一块激活和 kernel 最后退出者；核验 B-ready 与空槽归还的时间窗。把未覆盖的事件列成补采项。需要量插桩扰动时，在同一诊断版本内交替采 off、span 和 causal 并保留相邻 off 对照。
2. **第二轮只做一个候选。** 若首 tile 所需 lane 早已写齐但晚发，试提前该 lane 的 PUT。若包先到而目的卡取行或发布晚，试目标端优先拉取或缩短最后一次 MTE3 写完到行数发布的间隔。若活跃写回槽推迟最后一块 SwiGLU，试提前回收该槽。若 A/scale 已齐且 AIC 反复等 B-ready，试单投影预展开并实测新增 GM 读量。AIV0 等空槽时先查 AIC 消费和 L1 B 可用槽数。Combine 候选需要证明能推进当轮最慢 rank 的最后完成。每项写明预期前移的事件和否决证据。A/B 诊断之后使用 timer-off。先过 32 rank fixed golden、finite 和 counts，再执行正式 ABBA。平台异常轮按同一审计规则留档并重采。
3. **延用原性能验收。** 两机保持相同权重/输入 digest、路由、环境、清 L2、预热、profiler 和日志口径。每块收 32×30 次 kernel Duration。按同块本地第 n 轮取 32 rank max，使用线性插值分位数，主指标为 16–30 轮，同时保留全 30 轮和首轮。至少三组有效 A/B/B/A，报告 AB、BA 各自方向、三组改善分布、p50 相对改善中位数 ≥5%、p95 回退中位数 ≤1%、块尾 CV ≤3%；对照 p50 漂移超过 3% 时重查稳定性。15 个尾部样本的 p95 用于标准 A/B，服务尾延迟需要独立长测。
4. **拟接受候选做完整回归。** 32 rank fixed golden、160 轮 eager、160 轮 replay 逐位匹配及 8 轮交替调用；counts 逐项相同，输出有限且沿用仓内 golden 阈值。涉及 Dispatch/closure 时加零目标行、非均匀、全部跨机、跨 lane 边界、轮次变化和地址重用用例。BS96 验收后跑实际 M13/M15 和邻档 BS，未确认的路径单独标记。 [原优化验收与数值阈值](../benchmarks/results/mega32/ep32-bs96-20261206/MEGA32_OPTIMIZATION_PLAN_20261206.md)

## 留档要求

| 记录 | 最少需要的字段或文件 |
| --- | --- |
| 每次运行身份 | CASE/group/block/retry、日期、A/B 变更、source/wheel/JIT/patch/config 散列，两个节点实际加载身份，CANN/SHMEM 版本，plan、rank→node/Mesh/gateway、环境和 profiler 配置 |
| 输入与工作负载 | shape、seed、输入/权重/路由 digest、真实层号、专家物理槽与每层统计、每 rank 和每 lane 的本机/跨 Mesh/跨机行数、PUT 字节及 WQE 数、带宽测试方向及口径 |
| 因果 trace | invocation/epoch、rank/core/role/物理工位、wave、expert/M/N/K 或 source token、gateway/lane/QP、事件名及硬件或软件来源、rank 内原始 cycle 和频率、ready/issue/start/retire、等待对象与区间、是否走 direct UB、UB/event/在途槽高水位及 trace 缺失计数 |
| 性能与正确性 | 原始 profiler CSV、所有逐轮 max/慢 rank、全量与主窗口统计、退出码、每块平台审计、错误上下文、golden/finite/counts/eager/replay 结果，以及每个方向的接受或否决原因 |
| 归档位置 | 用新的 CASE 和结果目录保存全部尝试。Git 入库可分享的摘要、复现指令、patch、结构化指标和文件 SHA-256。大型原始日志保留于上机环境，同时登记位置及散列 |

### 复算口径

- 基线与 wave7 用各块 `perf_audit.json` 的 `all_32x30_us` 或对应原始 CSV，按每轮 32 rank 取最大值，检查每块行数和 rank 唯一性。每份旧设备 timer 从 28 个 AIC 各取首次 `AIC_GMM1_WAIT` 求交集；末波等待从最后完成 routed GMM 的 AIC 取 `wave=2, family=AIC_GMM2_WAIT` 的累计值。两项诊断都覆盖 32 rank × 3 repeat。
- P2 逐个 `*_events.json` 使用同 rank 的 `end_us/start_us`。先取最大 routed GMM 结束点所属工位，从其末波 GMM2 wait 选最长 span；按 `expert_id/row_start` 取该组结束最晚的 AIV_SWIGLU，通过 `n_tile/group` 匹配 GMM1。当前数据三个间隔均正值。计算同 AIV1 的其他 span 与 GMM1 end→SwiGLU start 的交集。另一组代理值是同一末波另一组全部 SwiGLU span 的最大结束时间。
- Combine 尾部按旧 `*_events.json` 的 `KERNEL_TIMING.end_us` 取每份最后一个核。当前 plan 的 owner 为 `kind=AIV, sub=1, group<24`。用于估算 owner 单侧空间时，分别取 owner 及其余核的最大结束时间，减同 rank 最早 timer 开始得到各侧时长。将当前 kernel 时长与仅由其余核决定的时长比较，另按 repeat 对两种时长分别取 32 rank 最大值，再比较两值之差。
- 路由复算遍历 `s=0..31, t=0..95, slot=0..5`，令 `i=(s*96+t)*6+slot`，目标 rank 为 `i%32`，目标本地专家槽为 `(i//32)%13`。对首 tile 按目标槽 0 分组，按 `source//16 != dest//16` 标记跨机，lane 为 `t//12`。对发送流量按每个源 token 是否至少一个跨机目的地去重。
