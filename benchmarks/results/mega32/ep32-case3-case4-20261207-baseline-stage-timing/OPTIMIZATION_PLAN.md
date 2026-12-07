# case3 / case4 延迟减半优化方案与上机 A/B 任务书

日期：2026-12-07。运行源码版本：`2a8d38c1`。基线数据版本：`6f0dde79`。

## 1. 给上机执行者

最终目标是 **case3、case4 的 BF16 kernel p50 分别降到同条件原版的 50% 或以下**。每个 BS 单独对照，先攻 BS256，再看 BS128；小 BS 单独立项。全表只在两 case 的 11 个点均通过时报告“全范围减半”。沿用 32 rank 的每轮最大 kernel Duration、原始输出语义和 P95 护栏。FP8 输入列为兼容性与回归项。若部署有实际流量权重，另附线上加权结果。

从源码 `2a8d38c1ba47dfa31740e9908367f03a80975814` 起步，结果提交为 `6f0dde7939b8ffe47bbc0da002d346ca1172cf6f`。本轮先跑同一原版 A、单核批建表 V、取消前台建表 R 三个版本；V、R 各自对 A 比较。胜者再与写回候选组合。每步记录“慢 rank 上哪个消费者提前、端到端还差多少”。下文给出预注册预算、失败后的分流和组合验收。所有新版本的实际收益均待 950PR 双机测量。[原始结果树](https://github.com/Fengfengst123/DeepEP/tree/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing)

## 2. 实际跑了什么

| case | H / I | routed 专家总数 / 本卡 | Top-K | shared | A8W4 小批默认每波 M-group 上限（源码推算） |
|---|---|---|---|---|---|
| case3 | 3840 / 1280 | 384 / 12 | 8 | 0 | 6 |
| case4 | 4096 / 1536 | 640 / 20 | 8 | 0 | 5 |

执行配置为两机 32 张 950PR、CANN 9.2.0、SHMEM HNS_1825，随机输入与权重、balanced 路由、seed 20261207。shared=0、路由分布和输入类型是本次基线取值，真实服务需另外对齐。两者都走 MTE+RoCE 通用 EP32 路径；BF16 输入在这里不触发 `bf16Decode` 特化。`UseRouteAllGather` 也未命中，8 个 Dispatch QP，16 个 Combine owner 位于工位 0～15 的 AIV0。没有 Shared GMM。对这两组任务，前期讨论的“交换量化核以提前启动 Shared”、DSV 5/6/2 分波、24 个 AIV1 owner 不能作为优化依据。默认每波容量按 28 AIC × 2 除以每 M-group 的 10 或 12 个 GMM1 列块后向上取整；实际分波还取决于有行的专家和行数。[实跑定义](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/CASES_AND_GOALS.md) · [路由及 owner 选择](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp#L106-L217) · [EP32 实际 launch 设置](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc_ep32/forward.cpp#L268-L287)

### 从原始 profiler 独立复算

按 Git blob 读取全部 1,728 份 `kernel_details.csv`，按十进制 Start Time 在本 rank 排序，各取 30 次 MegaMoE，共 51,840 个 Duration。每轮取 32 rank 最大值，再对第 16～30 轮取 p50 和线性插值 p95。44 个原版组合（两 case × 两种输入 × 11 BS）均与归档汇总相符。其余 320 份 CSV 是 timer 构建的常规 perf 采样。下表取 BF16，单位 µs。[原始 profiler 目录](https://github.com/Fengfengst123/DeepEP/tree/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/profiling) · [归档摘要](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/BASELINE_SUMMARY.json)

| BS/rank | case3 p50 / p95 | case4 p50 / p95 |
|---:|---:|---:|
| 1 | 149.14 / 151.40 | 164.17 / 166.25 |
| 8 | 177.22 / 181.06 | 265.38 / 269.03 |
| 16 | 192.04 / 196.15 | 277.24 / 280.48 |
| 32 | 223.96 / 226.32 | 304.64 / 306.26 |
| 48 | 257.99 / 259.58 | 337.51 / 341.00 |
| 64 | 284.29 / 287.27 | 362.22 / 365.59 |
| 72 | 296.91 / 300.77 | 379.15 / 380.60 |
| 96 | 340.32 / 343.17 | 411.92 / 413.95 |
| 128 | 409.96 / 413.92 | 469.89 / 476.68 |
| 192 | 526.63 / 530.08 | 605.32 / 610.70 |
| 256 | 657.64 / 663.85 | 712.76 / 720.43 |

逐份核对 BF16 accuracy，去重后 704 个 case/BS/rank 均通过原 CPU 混合误差门限，finite、counts 和 cumulative counts 均通过。CPU 参考允许舍入误差；B 另与 A 做固定输入逐位对照。FP8 输入只有性能数据。case4 FP8 BS8 p50/p95 为 266.01/374.50 µs，应保留离群轮。原版 BF16 与 FP8 的小幅差异不能单独度量量化成本，两种输入的初始化路径也有差异。每个性能点只有一个独立运行块，节点 0 的性能审计有 14 条平台错误，节点 1 为 0。旧数据用于定位和量级参考，正式对照需重采。[性能及正确性记录](https://github.com/Fengfengst123/DeepEP/tree/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/results)

同批 CSV 按后 15 轮的管线时间均值除以 kernel Duration 均值，BS256 的 AIC MAC 占比为 case3 18.2%、case4 21.8%，AIV MTE2 分别为 18.6%、24.7%。这些是一整个 kernel、所有工位的汇总；单个 AIV0 串行扫表时，其余数十核都可以很闲。case4 BS8 的 AIV MTE2 已达 28.4%，但读权重、取激活、机内通信都可能使用搬运流水，不能据此决定先改哪一条。实际 trace 应把迟到的生产者和受阻的消费者用同一块数据关联。

## 3. 减半需要省掉哪些时间

下表单位为 µs，参考目标取历史 timer-off p50 的一半；正式通过线用本轮配对的清洁原版 A 重新计算。只改一个局部阶段时，若它占端到端比例为 (f)、加速 (s) 倍，总节省比例约为 (f(1-1/s))，还要扣除流水重叠。要把 kernel 减半，必须从同一条关键路径上净省出半个原版的时间。

| BS/rank | 1 | 8 | 16 | 32 | 48 | 64 | 72 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| case3 目标 p50 | 74.57 | 88.61 | 96.02 | 111.98 | 129.00 | 142.15 | 148.46 | 170.16 | 204.98 | 263.31 | 328.82 |
| case4 目标 p50 | 82.09 | 132.69 | 138.62 | 152.32 | 168.76 | 181.11 | 189.57 | 205.96 | 234.95 | 302.66 | 356.38 |

**用相邻事件划账。** 下表前两行是 BS256 同一 rank 0 的诊断调用。D 为首个 Dispatch 开始，G 为最后一个 AIC GMM2 完成，U 为首个 Unpermute 开始；观测起止取首末保留事件。每一行四段连续，能相加。后两行是供排实验的**示例预算**，把入口和退出也计入首尾；各段可以重新分配，最终验收以 timer-off 整 kernel 为准。[原始阶段边界](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/TIMER_STAGE_SUMMARY.json)

| case / 口径 | 起点→D | D→G | G→U | U→终点 | 合计 |
|---|---:|---:|---:|---:|---:|
| case3 rank 0 观测 | 250.86 | 189.88 | 175.16 | 18.23 | 634.13 |
| case4 rank 0 观测 | 257.87 | 262.52 | 156.83 | 19.14 | 696.35 |
| case3 设计预算 | 45 | 174 | 78 | 31.82 | 328.82 |
| case4 设计预算 | 45 | 210 | 70 | 31.38 | 356.38 |

**仅把路由调快，剩余时间仍太长。** 即使在上述 rank 0 观测里把 D 之前的时间全部抹掉，D→观测终点仍是 case3 **383.27 µs**、case4 **438.48 µs**。case4 BS8 更突出：4 个采样 rank 的 D→G 就有 **172.5～175.0 µs**，整 kernel 的历史目标只有 **132.69 µs**；BS32 同样是 **184.9～189.4** 对 **152.32 µs**。这些跨运行比较用于筛选方案。实际可节省时间用新采的同一调用与配对 A/B 确认，保留原始 WAIT、kernel 边界和首次到达事件。

**每轮如何决定下一步。** 在 A 和每个获胜版本按每轮最慢 rank 列上面四段，并单列本地额外开销、rank 间波动和新的最慢核。用 `仍需节省 = 本轮timer-off p50 − 0.5 × 配对原版p50`。已经提前到计算背后的通信不再算下一步收益。若即使移除某候选所在的整个暴露区间也补不齐差额，当轮安排另一段的实验或新数据流；若同工况必要吞吐超过实测硬件可供给上限，则单列该 BS 的可行性缺口和需要改变的前提。

### 哪些等待有证据

设备分阶段摘要实际覆盖 **4 个 rank 合计**（0、8、16、24，每机两个），每 case 五个 BS。下表为四个 rank 的范围。Route 是各 rank 内最长的 `AIV_ROUTE_MASK` 核段；GMM2→Export 是最后一个 AIC GMM2 结束至最后一个 AIV export 段结束，两者之间可能包含多个并行工作。[设备阶段摘要](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/TIMER_STAGE_SUMMARY.json)

| case / BS | Route 最长核段 µs | GMM2→Export µs |
|---|---:|---:|
| case3 / 32 | 36.3–47.8 | 8.3–17.3 |
| case3 / 128 | 121.1–126.8 | 62.5–70.2 |
| case3 / 256 | 223.4–234.1 | 134.5–138.4 |
| case4 / 32 | 34.7–44.7 | 8.9–12.1 |
| case4 / 128 | 113.0–126.1 | 26.1–36.5 |
| case4 / 256 | 224.0–238.4 | 112.0–127.6 |

- **路由确有单核长尾。** case3 BS256、rank 0 的逐核日志里，工位 1 的 AIV0 用了 229.1 µs，第二长 25.6 µs。这两个数来自同一份明细。两者的差包括该核额外承担的工作，无法全部归给一个函数。源码里它先做本机 relay，等远端元数据，然后先发布 `MetaReady`，再独自生成 compact plan，最后仍要 relay 自己负责的远端专家。别的 relay 核此时可以动；本卡后续同步仍会被这个晚核拖住。这个 plan 的主要读者是后面的 **Combine owner**。这也给“让计划生成和 Dispatch 重叠”留下了独立的备选方向。[逐核日志](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/results/case3-core-detail.log.txt) · [leader 放行和建表次序](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L247-L287) · [plan 消费者](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L66-L94)
- **尾部要追最后进屏障的人。** 同一份 case3 BS256 明细，部分工位约 439.4 µs 已进入 export，约 575.5 µs 才放行。最晚进入的工位 7 AIV1 约 575.3 µs 才到，自己只等 0.2 µs。AIV0 owner 的归约/PUT drain 在 export 计时开始前，AIV1 的专家行写回也在之前。晚到者是 AIV1 可以缩小排查范围，但它也可能受其他核反压。单看早到者 136 µs 的 span 无法确定网络、归约或行写回谁慢。归档打印脚本把非空字符串 core_type 当布尔值，AIV 也被标成 AIC；这里按事件族、group 和 sub 还原角色。[逐核打印脚本](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/tools/timer_core_detail_remote.py) · [归约、屏障、commit、Quiet 的实际顺序](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1366-L1452)
- **case4 的小 BS 是另一类问题。** 按生成公式，BS1 每 rank 收 8 个路由行，激活 8 个本地专家；BS8 收 64 行，激活全部 20 个专家，每专家仅 3～4 行。GMM1 记录从 96 增至 240 个 tile 事件；四个 rank 的 GMM1 时间跨度从 45.8～47.1 增至 152.4～155.0 µs。期间 GMM2、激活、权重展开可交错。BS1→8 的 101.21 µs 跳变不能都归给权重加载；整 kernel 的 MAC 占比也不能排除少数关键 tile 在等权重。case3 同期为 80→120 个 GMM1 事件，延迟增加 28.08 µs。[路由生成](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/python/deep_ep_experimental/megamoe/benchmark.py#L120-L139) · [计时数据](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/TIMER_STAGE_SUMMARY.json)
- **BS1 的约 40 µs 仍待定位。** `compact_events` 主动丢弃 `WAIT` 和 `KERNEL_TIMING`；EP32 的常规 profiler 采样与随后写 timer buffer 是两批调用。不能拿跨 rank 的 profiler p50 减一次本地筛选后的 span，分摊成 kernel 头尾固定开销。先从现场取 `timer-raw/bs_*_rank_*_npu_time.bin` 和同构建 protocol；Git 有 CSV、family 摘要与部分逐核日志，未包含这些原始二进制。[解码过滤](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/python/deep_ep_experimental/megamoe/timer/breakdown.py#L14-L48) · [EP32 采样次序](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/python/deep_ep_experimental/megamoe/benchmark.py#L540-L569)

## 4. 版本 V：单核批量构建 compact plan

**假设。** BS256、Top-K8 下，每卡 leader 从远端路由记录处理 2,048 个专家 ID。当前标量循环逐项 bypass DCache 读取，再逐 token 写 mask、有效 token 列表和数量。两个 case 有相同的 ID 数、不同的 H/I，实测路由段随 BS 同步增长。第一刀保留同一个 owner 和既有同步，只替换 plan 的生成方式，能检验标量访存的因果贡献。

**A** 用原版。本节的 **B（版本 V）** 限定 HNS_1825、通用 relay、目标两个形状、Top-K8、shared=0；先以 BS≥32 为试验范围，报告门限。保持原 `RoceWaitCommit → MetaReady` 顺序、源 GM 地址、原 token 顺序、owner、QP 和后续 relay。以下分工属于 B 的同一次算法替换。

1. 复用 `LoadRailTopkIdsBatch` 的 GM→UB 紧凑搬法。每个 512 B **路由元数据包**有 127 个 int32 ID 和 1 个序号。BS256 读 17 个包，VF 只处理前 2,048 个有效 ID。Dispatch 的 FP8 数据包另有格式。先打印现场 `RailItemsPerBatch`，校验接收槽允许完整末包读取。单批容量不足就回退原实现并记录，不能截断。
2. 用已有 `RouteHostMasksVF<true>` / `StoreCompactPlan` 模式输出相同的 `count | mask[token] | 升序有效 token 列表`。BS256 的有效 ID 占 8,192 B，完整去标记 DMA 可能写入 17×508 B 再对齐；结果工作区公式为 `(2×align8(BS)+8)×4`，BS256 为 2,080 B。画出实际 UB 地址与存活期，校验 ID、结果、预置 reset、relay 及 RoCE scratch；尾包无效区只能在 DMA 完成后复用。这两个 shape 原先未触发 host 的 shared-table plan 空间检查，B 分支需补相应容量判断。保持 MTE2→Vector、Vector→MTE3、MTE3 完成后再复用，核验 relay 正常取数。若直接复用 helper 会覆盖活区，使用已核实空闲的区间传入输出缓冲。
3. 在独立诊断运行中比较 A/B 的每个有效 plan 字，包含 mask=0、全部在对端、混合 Top-K、不同槽落同一目的 rank、末包跨界和连续 epoch。批量拷贝会同时改变读法与输出写法，此轮归因于“整个 plan 构建”，进一步拆成 load-only 仅在需要解释剩余差异时进行。[标量实现](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L139-L160) · [已有紧凑搬入](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_send_mask.hpp#L337-L351) · [已有 VF 与结果写回](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_send_mask.hpp#L40-L64) · [host UB 规划](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc_ep32/forward.cpp#L113-L161) · [CANN 的 Compact 搬运语义](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0265.html)

**怎么证伪。** 同一 rank/调用记录本机 relay 结束、远端 marker 首次观察、MetaReady 发布、plan 起止、leader 自己的远端 relay 完成、最后一个路由核完成、首个 Dispatch、首个 GMM1 和 kernel 结束。只记状态转折；区分 DMA 提交与完成。如果 plan 很短、耗时在 marker 前，改查源侧打包/提交和元数据到达。如果 plan 变快但首个 Dispatch 没有前移，找新的最慢 relay 或输入同步；如果 Dispatch 提前而慢 rank 端到端未改善，再查尾部。以旧基线折算，2% 门槛在 BS256 分别约为 **13.15 / 14.26 µs**，这是验收尺度。

## 5. 下一轮的三个路由版本与两个收尾版本

### A / V / R：比较两种路由实现

**V** 是上一节的单核批建表。**R** 检验另一个问题：这张跨机回传计划本来是给 Combine 用的，Dispatch 启动前能否完全省掉它？先在 A 上做 V 和 R 两个独立 patch。R 只用于该通用、无 shared、无 early closure 的配置。

- **R 的做法。** 在通用 relay leader 收到元数据后照常发布 `MetaReady`、中继其负责的专家记录，跳过 `BuildCompactPlan`。16 个 AIV0 owner 各在首次归约前，只读对端原始路由中自己的连续 token 段，用现有 `InitializeHierarchicalCombineProgressRange` 的 256 B 搬运及 mask 计算逻辑填私有状态。保留完整的 token 列表、expectedRows 和单 QP writer。BS256 每个 owner 只负责 16 个 token、128 个 ID；balanced 下其中 8 个 token 要回传。新路径使建表成本从一个核串行挡 Dispatch，变成在 16 个 owner 首次消费时支付。
- **实现约束。** 用同一个显式模式控制建表端与消费端，不能仅将 `compactPtr` 置空。读取路由需在本轮 marker 已认证、Dispatch 和所占 scratch 退役之后；重复执行不会重新初始化。保持空 owner 的 commit、源缓冲到 Quiet、每 token 的 Top-K 次序。区间分工与旧的有效 token 列表分工在偏斜输入下可能把工作集中到少数 QP；记录每 owner 的有效 token 数、等就绪时间、最后 PUT/Quiet。源端如走按 token 计算 incoming QP 的路径，必须与新分区一致，本轮仅启用全体 QP 已收齐才读的通用分支。
- **赢在哪里才选谁。** V 检查单核 plan 与首个 Dispatch 是否同时提前；R 检查首个 Dispatch 是否提前、末 owner 是否把省下的时间又花回去。按每个 shape/BS 选择 timer-off 端到端优者。若两者都输，先读 marker 之前的时间和 leader 自身 relay 的结束时间。对于 BS1/8，先测原版分段，短前台循环不足以支付新增 owner 初始化时，保留原版。随机及偏斜路由要逐 token 验证单 owner、mask、空 lane 和逐位输出。[远端元数据与 leader](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L256-L287) · [已有 owner 分区分支](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L66-L94) · [分段读 ID 的实现](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_combine.hpp#L35-L91)

### W：AIV1 批量读取专家结果的投递地址

在 `CrossExpertCombinePipeline::IssueSlice`，AIV1 对自己负责的连续专家行，当前**每一行**都执行一次 `PreloadWaveCombineMetaInfo(..., 1, 0)` 并等待搬运，再发该行。BS256 每卡处理 2,048 条专家行，关键信号是末批 BF16 行何时真正写回。先记录 `owned.count` 分布、每个调用的 MTE2→Scalar 时间、结果到达/发出时间及最后进入 export 的核。

**W 的唯一改动**是按已有 metadata UB 容量对本核连续行分小批预取，用每行的 metadata 子视图驱动原 Send；保持原双槽、Retire、目的地址、写回次序和调度优先级。仓内已有同种元数据批读取法可借。若大量 slice 的 owned.count=1，或者省了 MTE2 同步却没有提前慢 rank 最后一行，停止扩大批量；再决定是否值得设计跨 slice 收集。若扩大批量延后了同一 AIV1 上已就绪的激活，回退或减小批量。判据是对应 G→U 和总 Duration，而非搬运调用次数。[当前逐行循环](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_pipeline.hpp#L22-L49) · [批量 helper](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp#L423-L436) · [已有使用点](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp#L1313-L1321)

### F：全远端 token 在网关完成最后一次 BF16 舍入

**值得单独做的传输实验。** 实际 balanced 公式每个 token 的 8 个专家分布在 8 个连续、按 8 对齐的 rank 上，16 卡主机的边界不会切开这组 rank。BS256 每源卡的 128 个跨机 token **全部贡献都在对端**。当前网关已按原顺序算 FP32，源卡针对这类 token 仅复制 FP32 partial，shared=0，然后 `CAST_RINT` 成 BF16 输出。此处有机会把已有的最终舍入挪到网关，不改变数学加法顺序。

- F 仅在双方按本轮真实 ID 得出 **全部 K 个有效槽均在对端、shared=0、最终输出 BF16** 时启用；若有无效槽，本版保守走原路。网关完整 FP32 归约后使用同一 Ascend cast 和舍入模式，用原 H×4 **槽间距**发送其中 H×2 字节；源卡按相同格式判断，只在 commit 放行后将 BF16 有效区复制到输出。混合 token 一律传 FP32，并保留源端局部和相加。两端版本与 wire 模式一致；保留 epoch、空 lane、Quiet、回放地址生命期。增加逐位测试，覆盖舍入中点附近、负零、允许范围内的极值以及纯本机/纯远端/混合 token 在同一 QP 上交错。
- BS256 每对单向少传 **983,040 B / 1,048,576 B**（case3/4），按 25 GB/s 对应 **39.32 / 41.94 µs 链路服务量**。网关多一次 cast、源端少一次 cast，去掉的字节可能本已被计算覆盖。分开记录 eligible 比例、实际 WQE 字节、末 token ready、net commit→输出落地、两端耗时；若真实路由中 eligible 极少，按真实占比出报告。该版涉及内部传输格式，单独做正确性/兼容回归，双方均实现再开关。保持旧 wire 的 W 仍可独立验收。[源卡原 FP32 复制/相加](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_unpermute.hpp#L224-L249) · [最终舍入](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_unpermute.hpp#L310-L333) · [网关单行 PUT](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L147-L185)

### 中段与小 BS 的专门验证

1. **先量能提供的吞吐。** 在同一设备、相同 shape、相同 L2 冲刷和 NZ 权重布局上，分别测实际 W1/W2 的 packed 读、读+FP4→FP8 展开及 L1 供数、带输入和 scale 的真实列块乘，记录有效字节数、可用的 L2/HBM 计数、B-ready/空槽等待和 tile 覆盖。保留激活或输出校验避免空工作。BS8 时，case4 的 20 个活跃专家有 `20×3×4096×1536/2 = 180 MiB` 不同的 FP4 权重，case3 是 84.375 MiB（均不含 scale/padding）。若每轮各从 GM 取一次，为了在**整个目标时限**内供应它们，已经分别需要 **1.42 / 1.00 TB/s**。把 case4 全部预展开为 FP8 会变成 360 MiB 和约 2.85 TB/s。按实测缓存命中和重复读修正；链路线速不能代替权重带宽。BS256 每卡路由 2,048 行，两 GMM 合计有用工作量按 `6×H×I×2048` 约为 60.40 / 77.31 GFLOP，目标时限内相当于 183.7 / 216.9 TFLOP/s。按实际稀疏 tile 和填充测量，有效值与芯片峰值单列。
2. **把两种计算侧手段分开。** case4 BS8 若波间空隙大，用下表的 5→7 实验。若 GMM1 写完至末块 SwiGLU 开工长期被 GM 往返拖住，则单测短 tile 的 FIX→配对 AIV1 UB 通路。先统计能命中短 tile 的比例、producer/consumer 序号与回退次数。通用形状需显式规划 Dispatch UB、FIX 目的区、event 和槽归还；仅对满足几何与容量限制的 tile 放行，保留原 GM fallback。若主要是 AIV0 等 L1 空槽，扩大权重预取反而会增加拥塞；若 AIC 在等 B-ready 且有空槽，则试单投影的 K 窗口/权重供给。K 窗口的 AIC/AIV0 两端必须一致。[短 tile 与 UB 约束](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/README.md) · [动态 K 窗口](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/a8w4_k_plan.hpp)
3. **BS1 的固定开销另测。** 分离 kernel 入口、发元数据/首个活跃 payload、首个 tile、最后一行、空 owner commit、host 同步、Quiet/退出。只在固定协议控制实际拖住结束时试一个 tiny-BS 版本：单独减少 BS1 的活跃 Combine owner 数，配套更新生产与消费映射、空队列协议及 unpermute 分工。尤其要为前面已用于 Dispatch/元数据的每个 QP 保留本地完成和缓冲释放，不能仅改一个常量。用每批都换 Top-K、空远端、连续两轮方向翻转复测。若同口径固定协议与非重叠计算的下限已超过目标，报告缺口；真实输入不能使用预制的 balanced 路由绕过运行期开销。

## 6. 其他由 trace 触发的独立实验

| 顺位 | 改哪里、为什么 | 开始和否决条件 |
|---|---|---|
| 2．大 BS 的 Combine 尾部 | 在 AIV1 记录每个末批 GMM2 行 ready、写回 issue/retire；在 16 个 AIV0 owner 记录最后所需 BF16 行首次 ready、归约起止、每 QP 的 PUT/commit/Quiet、每个核到 export 的时间。若等待集中于已完成行仍未提交写回，B 只试在安全调度点提前交付一个已完整的行批，保留 SwiGLU 优先级及 UB 槽生命周期。若归约 owner 多数时间重复探测已消费项，单独测跳过零 mask 的扫描。 | 在同轮最慢 rank 上预测最后退出者能前移再做。若结果行本来就晚产出则回查 GMM2。当前 AIV0 完成其 prologue 后归约，大块 UB 与权重工作区有生命周期约束；直接把阻塞 drain 塞入每波有反压风险。不得删除 export/host 屏障，不改变每 token FP32 归约次序。 |
| 3．case4 BS8 的 GMM 调度 | 记录 28 个工位每波的真实专家数、tile 归属、A/scale/权重就绪、空槽归还、激活及 GMM2 等待。若长尾集中在波间和空闲工位，只对 case4 BS8 在原版上单测 **5→7 个 M-group/波**：7 个专家恰有 84 个 GMM1 列块与 112 个 GMM2 列块，对 28 工位均为整数轮；最后一波有 6 个专家。 | 这是对独特 H/I 与活跃专家数的假设。轮转分配、权重供给和尾波会影响实际并发，扩大首波还可能推迟首个 GMM2。先用同一 BS、相同总路由行，对照 8 个与 20 个活跃专家作为诊断，固定每 token 的目标 rank/跨机分布，每组自有 golden；正式 5→7 只用原 balanced 输入，独立 ABBA。若 AIC 主要等权重，就先测供给与空槽双向等待，不扫 wave。 |
| 4．跨机字节与 BS1 固定项 | 两种 H 的通用 Dispatch 都是每行 9×512 B。此 balanced 生成器在 BS256 每源卡恰好 128/256 个 token 需要对端，当前整 lane 发全部。单对单向有效 25 GB/s 假设下，跳过纯本机行理论少 589,824 B，字节服务时间约 23.59 µs。反向 FP32 partial 分别为 128×H×4，对应 78.64/83.89 µs 的链路服务量。BS1 另取完整同 rank kernel 边界与 WAIT。 | 只有确认线速/排队压住末行，才试按需发送；本合成路由每四个 token 为两个同机、两个跨机，保持原位置会增加 PUT 碎片，且要保护原 lane 尾就绪证明与空 lane。先测真实流量、WQE、包尾、物理链路口径。上述时间可与计算重叠，不能从 kernel 时间直接扣除。 |

若 V 与 R 后前端仍占主导，比较各 relay 核的最后完成时刻，再评估按源端生产主机掩码或机内路由 AllGather。后者同时改动中继流量和 UB 规划；先按实际 BS 量新增字节、阶段并发峰值和新慢核，单独立项。

## 7. 上机顺序、组合与最终验收

| 轮次 | 现场做什么 | 决策与交付 |
|---|---|---|
| 0 | 清洁原版 A；BS256、128 取相邻的 D/G/U 边界，case4 BS8、两 case BS1 取完整 WAIT、权重与 host 尾部；独立复测 25 GB/s 的单对单向及多对并发口径 | 输出每个 BS 的端到端、最慢 rank、关键核和可行性预算。若对照漂移，先重采配对 A。 |
| 1 | 两 case BS256 **A/V/V/A**、**A/R/R/A**，BS128 再做相同对比。保留独立 A；检查 FP32 归约、路由所有权与逐位结果 | 择优得到 X，报告 plan 省时、首 Dispatch 提前、尾端代价、实际 p50 与剩余差额。V/R 只选一条进入组合。 |
| 2 | 先用 rank 本地证据在 W、F 中选择 Y；测 A、X、Y、X+Y 的完整组合，各自有独立 patch/开关；另检验中段候选 Z | 比较 Y 在 A 与 X 上的边际收益；若 Y 单用与叠加效果方向不同，以组合的独立复测决定。probe/批写回/最终 cast 等单项分别建 B。可保留正确但单用未到 2% 的组件，仅以预注册组合的实测决定取舍。 |
| 3 | 用组合版本对**原始 A**做三套及以上有效 ABBA，扩展到两个 case 的 11 个 BS。若只有个别区间适用，运行时选择已验证的路径，额外在边界 BS 和动态切换时验证 | 每个点报原版/组合 p50、p95、配对方向、加速倍数、绝对缺口。单点改进不足 50% 就列为未达标；已达标的 BS256 可独立交付。 |

`交互量(µs) = T(X+Y) − T(X) − T(Y) + T(A)`，T 为同 case/BS、同口径 timer-off 的 p50。正值表示组合收益比各自相对 A 的收益之和少，解释时同时报告配对波动。局部变体筛选后，最终结论必须与原始 A 建立独立对照。

### 执行与留档

1. **准备 A/B。** 两端固定源版本、CANN/SHMEM、权重与输入、rank→物理卡映射、设备时钟、预热和 cache 冲刷。A/B 使用独立安装目录、JIT cache 与输出目录；保存 source diff、运行中 extension 和 JIT kernel SHA-256，核验设备 plan、轮次、代码分支命中计数。现场有 14 条平台错误的历史，先确认设备和双机通信健康，原口径 A 的两端日志干净再计正式结果。记录失败运行，修复后重采。
2. **机制诊断。** A、B 均在 case3/4 BS32/128/256 各采同构建的 off 与诊断调用，优先原 4 rank 并补常规 profiler 找出的实际慢 rank；每点至少 3 个独立调用。先保存原始 bin、schema、事件丢弃或溢出数、解码命令。归档脚本会将 bin 从 perf 移到同一远端 run 的 `timer-raw/`，要单独打包。用同 rank 时钟算耗时，用 epoch/source/token/lane 连接跨机因果。
3. **正确性。** 在两个 BF16 case 全 11 个 BS、全部 32 rank 跑现有 CPU quantization-aware golden、finite、逐专家 counts、累计 counts。对相同输入比较 A/B 输出字节、plan 有效字和路由行次序；加一组 random-balanced 和全本机/全对端、多次连续调用及 graph replay。FP8 若走到 B，补 FP8 的独立 accuracy 与回归。保留原校验阈值、seed、摘要、首个不匹配位置。
4. **正式 ABBA。** 每个 case 用 BF16、balanced、20 次预热、30 次计时、相同 legacy-read L2 冲刷和 profiler 设置，timer off。每块完整扫原配置 11 个 BS，同 case 依次 A1/B1/B2/A2，至少三套独立有效 ABBA；每块有独立 run ID。若机时不足，先在 BS256 做一次四块筛选，达到机制和方向预期再跑全表，不据筛选轮宣布通过。用现有控制机 runner，可复用以下命令模板。A/B 的构建根应在两端同路径可用，控制机的模板、case JSON、脚本存放位置依现场既有目录填写；prepare_case.py 中的模板依赖和控制机路径需先核实。四个块使用不同 RUN_ID 和空闲端口。[runner 参数](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/tools/prepare_case.py) · [执行与汇总](https://github.com/Fengfengst123/DeepEP/blob/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/tools/run_stage_remote.py)

```bash
# 每块一次。VARIANT_ROOT 按 A1/B1/B2/A2 选择，CONFIG 为 case3.json 或 case4.json。
python "$TOOLS/prepare_case.py" --case "$RUN_ID" --config "$CONFIG" --input bf16 \
  --port "$PORT" --root "$RUNS" --variant-root "$VARIANT_ROOT"
python "$TOOLS/run_stage_remote.py" --case "$RUN_ID" --root "$RUNS" --mode perf
# 正确性用独立 RUN_ID，以上第二条的 --mode 改为 accuracy，并使用对应 case 的 golden。
```

5. **判定。** 每轮用本地发射序对齐 32 个 rank，取最大 kernel Duration，再对第 16～30 轮做线性插值 p50/p95；同时保留整 30 轮和首轮。归档 `profiling.json.mean_us` 用的是 rank-min，不能作主指标。单项沿用 2% 作为筛选尺度。最终组合的预注册口径为：每套 ABBA 计算 `B1/A1` 和 `B2/A2` 的 p50 比值，二者取较大值；在至少三套有效 ABBA 中对该值取中位数，**≤0.50** 才判该 case/BS 的 p50 减半。相同方法计算 p95 比值，中位数须 **≤1.01**；平台 ERROR 为零、正确性全过。保留每一套每个方向的真实值与异常原因。BF16 的 22 个主配置逐点标通过/未过，避免原先的 2% 门槛或单个阶段翻倍被误报为完成总目标。服务 P95 另做长跑；合成 balanced 达标只覆盖该分布。
6. **提交交付。** 给每块附双机退出码、平台日志、构建/JIT 身份、输入/权重 digest、case JSON、每轮 rank-max 和慢 rank、两端原始 CSV、未裁剪 timer 或可取回的位置和 hash、A/B patch 与 replay 复现方式。交付一张“leader 的 plan 节省多少 → 首个 Dispatch 前移多少 → 全机端到端前移多少”的同口径对照表，同时列出反例和回退点。只在诊断窗口解释因果，验收采用 timer-off。
