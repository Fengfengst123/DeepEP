# EP32 case3 / case4 优化复核与下一轮上机 A/B 任务书

## 给上机执行者

从源码 `2a8d38c1ba47dfa31740e9908367f03a80975814` 起步，读取结果提交 `6f0dde7939b8ffe47bbc0da002d346ca1172cf6f` 下的配置、两端构建身份和 runner。**首轮做一个性能改动：将通用 EP32 relay leader 构建 compact plan 的逐项 GM 访问改为单核批搬和向量化。** 主测两 case 的 BF16 BS256，次测 BS128，BS32 看交叉点，BS1/8 检查固定开销。先跑干净 A 和分段诊断，再跑 B。将每项交付放入新的结果目录，回传原始文件和结论。本任务书不包含设备实测的新收益。[完整结果树](https://github.com/Fengfengst123/DeepEP/tree/6f0dde7/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing)

## 实际跑了什么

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

## 实验 1：单核批量构建 compact plan

**假设。** BS256、Top-K8 下，每卡 leader 从远端路由记录处理 2,048 个专家 ID。当前标量循环逐项 bypass DCache 读取，再逐 token 写 mask、有效 token 列表和数量。两个 case 有相同的 ID 数、不同的 H/I，实测路由段随 BS 同步增长。第一刀保留同一个 owner 和既有同步，只替换 plan 的生成方式，能检验标量访存的因果贡献。

**A** 用原版。**B** 限定 HNS_1825、通用 relay、目标两个形状、Top-K8、shared=0；先以 BS≥32 为试验范围，报告门限。保持原 `RoceWaitCommit → MetaReady` 顺序、源 GM 地址、原 token 顺序、owner、QP 和后续 relay。以下分工属于 B 的同一次算法替换。

1. 复用 `LoadRailTopkIdsBatch` 的 GM→UB 紧凑搬法。每个 512 B **路由元数据包**有 127 个 int32 ID 和 1 个序号。BS256 读 17 个包，VF 只处理前 2,048 个有效 ID。Dispatch 的 FP8 数据包另有格式。先打印现场 `RailItemsPerBatch`，校验接收槽允许完整末包读取。单批容量不足就回退原实现并记录，不能截断。
2. 用已有 `RouteHostMasksVF<true>` / `StoreCompactPlan` 模式输出相同的 `count | mask[token] | 升序有效 token 列表`。BS256 的有效 ID 占 8,192 B，完整去标记 DMA 可能写入 17×508 B 再对齐；结果工作区公式为 `(2×align8(BS)+8)×4`，BS256 为 2,080 B。画出实际 UB 地址与存活期，校验 ID、结果、预置 reset、relay 及 RoCE scratch；尾包无效区只能在 DMA 完成后复用。这两个 shape 原先未触发 host 的 shared-table plan 空间检查，B 分支需补相应容量判断。保持 MTE2→Vector、Vector→MTE3、MTE3 完成后再复用，核验 relay 正常取数。若直接复用 helper 会覆盖活区，使用已核实空闲的区间传入输出缓冲。
3. 在独立诊断运行中比较 A/B 的每个有效 plan 字，包含 mask=0、全部在对端、混合 Top-K、不同槽落同一目的 rank、末包跨界和连续 epoch。批量拷贝会同时改变读法与输出写法，此轮归因于“整个 plan 构建”，进一步拆成 load-only 仅在需要解释剩余差异时进行。[标量实现](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L139-L160) · [已有紧凑搬入](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_send_mask.hpp#L337-L351) · [已有 VF 与结果写回](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_send_mask.hpp#L40-L64) · [host UB 规划](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c/experiments/megamoe/csrc_ep32/forward.cpp#L113-L161) · [CANN 的 Compact 搬运语义](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0265.html)

**怎么证伪。** 同一 rank/调用记录本机 relay 结束、远端 marker 首次观察、MetaReady 发布、plan 起止、leader 自己的远端 relay 完成、最后一个路由核完成、首个 Dispatch、首个 GMM1 和 kernel 结束。只记状态转折；区分 DMA 提交与完成。如果 plan 很短、耗时在 marker 前，改查源侧打包/提交和元数据到达。如果 plan 变快但首个 Dispatch 没有前移，找新的最慢 relay 或输入同步；如果 Dispatch 提前而慢 rank 端到端未改善，再查尾部。以旧基线折算，2% 门槛在 BS256 分别约为 **13.15 / 14.26 µs**，这是验收尺度。

## 下一顺位的独立实验

| 顺位 | 改哪里、为什么 | 开始和否决条件 |
|---|---|---|
| 2．大 BS 的 Combine 尾部 | 在 AIV1 记录每个末批 GMM2 行 ready、写回 issue/retire；在 16 个 AIV0 owner 记录最后所需 BF16 行首次 ready、归约起止、每 QP 的 PUT/commit/Quiet、每个核到 export 的时间。若等待集中于已完成行仍未提交写回，B 只试在安全调度点提前交付一个已完整的行批，保留 SwiGLU 优先级及 UB 槽生命周期。若归约 owner 多数时间重复探测已消费项，单独测跳过零 mask 的扫描。 | 在同轮最慢 rank 上预测最后退出者能前移再做。若结果行本来就晚产出则回查 GMM2。当前 AIV0 完成其 prologue 后归约，大块 UB 与权重工作区有生命周期约束；直接把阻塞 drain 塞入每波有反压风险。不得删除 export/host 屏障，不改变每 token FP32 归约次序。 |
| 3．case4 BS8 的 GMM 调度 | 记录 28 个工位每波的真实专家数、tile 归属、A/scale/权重就绪、空槽归还、激活及 GMM2 等待。若长尾集中在波间和空闲工位，只对 case4 BS8 在原版上单测 **5→7 个 M-group/波**：7 个专家恰有 84 个 GMM1 列块与 112 个 GMM2 列块，对 28 工位均为整数轮；最后一波有 6 个专家。 | 这是对独特 H/I 与活跃专家数的假设。轮转分配、权重供给和尾波会影响实际并发，扩大首波还可能推迟首个 GMM2。先用同一 BS、相同总路由行，对照 8 个与 20 个活跃专家作为诊断，固定每 token 的目标 rank/跨机分布，每组自有 golden；正式 5→7 只用原 balanced 输入，独立 ABBA。若 AIC 主要等权重，就先测供给与空槽双向等待，不扫 wave。 |
| 4．跨机字节与 BS1 固定项 | 两种 H 的通用 Dispatch 都是每行 9×512 B。此 balanced 生成器在 BS256 每源卡恰好 128/256 个 token 需要对端，当前整 lane 发全部。单对单向有效 25 GB/s 假设下，跳过纯本机行理论少 589,824 B，字节服务时间约 23.59 µs。反向 FP32 partial 分别为 128×H×4，对应 78.64/83.89 µs 的链路服务量。BS1 另取完整同 rank kernel 边界与 WAIT。 | 只有确认线速/排队压住末行，才试按需发送；本合成路由每四个 token 为两个同机、两个跨机，保持原位置会增加 PUT 碎片，且要保护原 lane 尾就绪证明与空 lane。先测真实流量、WQE、包尾、物理链路口径。上述时间可与计算重叠，不能从 kernel 时间直接扣除。 |

若 B1 的 plan 仍显著推迟 Dispatch，另开一个实验把 plan 提前预制或交给空闲 AIV 与 relay 重叠。plan 有跨阶段读者，必须给每个 Combine owner 提供本轮有效的 plan-ready，在其首次初始化前 acquire，并验证下一轮的地址复用。只有 B1 之后仍有残余关键路径时，才值得增加这种同步。

## 上机执行单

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

5. **判定。** 读每个 rank 的 `kernel_details.csv`，按本地发射序对齐，取每轮 32 rank max 后对第 16～30 轮算 p50/p95，另存完整 30 轮和首轮。仓里 `profiling.json.mean_us` 默认为 rank-min，不能作为本实验主指标。分别报 `1−B1/A1` 与 `1−B2/A2` 的 p50 改善，以及对应的 p95 回退。沿用该提交提出的 **p50 至少改善 2%、p95 回退至多 1%**。建议预注册每个 case 的 BS256 为独立主点，两方向一致、三套配对结果的中位数达标、正确性通过且平台错误为零才接受该点；BS128 和其他 BS 逐点报告。只在一个 case 或 BS 区间获益，就收窄启用范围后复测，不用跨点平均掩盖回退。15 个尾部样本的 p95 保留原口径，服务尾延迟结论另做长测。
6. **提交交付。** 给每块附双机退出码、平台日志、构建/JIT 身份、输入/权重 digest、case JSON、每轮 rank-max 和慢 rank、两端原始 CSV、未裁剪 timer 或可取回的位置和 hash、A/B patch 与 replay 复现方式。交付一张“leader 的 plan 节省多少 → 首个 Dispatch 前移多少 → 全机端到端前移多少”的同口径对照表，同时列出反例和回退点。只在诊断窗口解释因果，验收采用 timer-off。
