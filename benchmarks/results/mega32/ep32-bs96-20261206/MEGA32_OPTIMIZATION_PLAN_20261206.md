# MegaMoE EP32：BS96 优化方案

依据：2026-12-06 的 timer-off 基线及原始 profiler CSV。输入为 BF16、每 rank BS96/H5120/I2304、416 个 FP4 routed 专家、Top-K6、1 个 native FP8 shared 专家。源码 HEAD `2a8d38c1ba47dfa31740e9908367f03a80975814`。

本次交付确定实验顺序和验收条件，候选优化尚未实现。完整基线见 [MEGA32_BASELINE_20261206.md](EP32_BASELINE_ARTIFACTS_20261206/attempt_03/perf_audit.json)。

## 实测证据与选择

第一份有效采样 CASE03 的第 16–30 轮，每轮取 32 rank 最大 kernel Duration，p50 **304.756 μs**、p95 **307.1184 μs**，CV **0.484%**。两节点对应尾部均值分别为 303.7183、303.5235 μs；rank 尾部均值约 300–302 μs，未见固定节点明显落后。

每个专家接收 44 或 45 个 token，每 rank 总计 576。该 balanced 用例已很均衡，优先改变 EPLB 缺少证据。真实热点和模型专家摆放需要另设用例。

CASE03 尾部 15 轮、32 rank 的 profiler 指标按 rank 均值再平均：

| CSV 原字段 | 实测均值 | 用途与限制 |
|---|---:|---|
| `aic_mac_ratio` | 0.312925 | 记录 AIC MAC 活动比例，不能直接换算为可消除的延迟 |
| `aic_scalar_ratio` | 0.471717 | 支持检查小 M、多专家任务的调度和标量开销 |
| `aic_mte1_ratio` / `aic_mte2_ratio` | 0.298194 / 0.296348 | 检查装载与计算重叠 |
| `aiv_vec_ratio` / `aiv_scalar_ratio` | 0.164623 / 0.368156 | 检查激活、调度和就绪扫描 |
| `aiv_mte2_ratio` / `aiv_mte3_ratio` | 0.442433 / 0.266656 | 检查搬运、UB 切换和 Combine 行流水 |
| `cube_utilization(%)` | 87.978552% | 单独保留 profiler 定义，不与上述 ratio 混作同一种利用率 |

这些是整个 kernel 的计数器指标，管线可以重叠，比例不可相加为端到端时间。它们没有证明 RoCE、某条 QP 或某个阶段已经成为瓶颈。当前更适合优先检查 **wave 调度与 AIV/Combine 的重叠**，再按关键路径验证 QP/owner 配置。

## 第一步：补齐关键路径诊断

在独立环境和 JIT cache 中构建 `DEEPEP_MEGAMOE_TIMER=ON` 的诊断 wheel，保持模型、权重、路由、专家摆放和硬件映射一致。timer-on 数据只解释依赖；所有正式 A/B 使用 timer-off。

已有 timer 定义位于 [ascend_timer_v2.hpp](../../../../experiments/megamoe/csrc/kernels/mega_moe_common/common/ascend_timer_v2.hpp)。它覆盖 input sync、GMM1/GMM2 wait/compute、SwiGLU、Dispatch、Combine、export、final wait、unpermute，含任务坐标和 wave ID。已有 breakdown 以 rank 内末完成 AIC 的区间分析重叠，不能累计所有核耗时来表示端到端延迟。

现有 timer 没有细到每 QP 的 ready→PUT、commit、Quiet，也没有完整区分所有 BF16 Combine ring 的 issue/retire/drain。仅在这些候选确有必要时，在诊断副本增加事件：rank/core/lane/QP、token或slice、ready时刻、issue、completion、末行、closure、commit、Quiet。使用 rank 内单调周期；跨 rank 只比较事件关系与各自时长。

每份诊断应回答：首个 GMM tile 是否等 Dispatch；末完成 GMM2 是否等激活/装载；末行就绪后 Combine 是否排队；closure/commit/Quiet 是否拖长尾部。针对最慢 rank 和相邻 rank 各看完整依赖，不凭某次 rank0 的时间线决定方案。

## 单因素候选顺序

| 优先级 | 候选与源码位置 | 启动条件 | 最小实验 | 收益证据与否决条件 |
|---|---|---|---|---|
| P1 | Wave / GMM 调度：[forward.cpp](../../../../experiments/megamoe/csrc_ep32/forward.cpp#L260-L291)、[wave 调度](../../../../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L118-L131) | GMM 窗口存在调度/装载空隙，改变分组可能覆盖等待 | 在诊断副本单独比较有效 wave4、5、6；每个变体记录实际 tiling 和 wave 列表 | 末 GMM2 提前、全 rank p50/p95 改善；若只是把等待移至 Combine 尾部则否决 |
| P2 | AIV1 优先级与 Combine ring：[ProcessAiv1PriorityStages](../../../../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L499-L589)、[combine pipeline](../../../../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_pipeline.hpp) | 已就绪任务排队、频繁 drain 或单 token 扫描在关键路径 | 先单独评估 ready-token 扫描预算或任务切换；再独立比较 BF16 ring2 与当前 ring4 | ready→issue 和 drain 等待减少，GMM2 不被饿死；若末行本身迟到则转查上游 |
| P3 | Dispatch QP / Combine owner：[配置常量](../../../../csrc/common/megamoe_combine_config.hpp)、[hierarchical reduce](../../../../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L188-L241) | timer/诊断事件证明某 lane 排队或归约 owner 工作量失衡 | 固定 Combine24 单独比较 Dispatch4/8；随后固定 Dispatch8 单独比较 Combine16/24，先核实 owner/arena/metadata 支持 | 每 QP 字节、排队和尾部同步均改善；配置数增加而有效工作不变则否决 |
| P4 | BF16 行归约与末尾重叠：[ordered reduce](../../../../experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L99-L185)、[export/final wait](../../../../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1351-L1476) | 末行已经齐备，但归约/commit/Quiet/unpermute 的剩余尾部占比明显 | 每次只改一个就绪扫描或重叠边界，先证明 UB/event 所有权可分离 | 尾部缩短且源缓冲生命周期正确；只缩短局部 timer、kernel 不变则否决 |
| P5 | EPLB / 专家摆放 | 新的真实热点用例出现专家接收 p95/max 失衡，关联慢 rank | 独立覆盖真实路由、跨机 token 比例和共享专家负载 | 计数与 GMM 完成时间更均衡且全 rank 延迟下降；本次均衡 BS96 不作为收益依据 |

wave5 在 BF16 路径的第二个 wave 存在 **6 groups** 特例，比较时要记录实际调度，不能只比较 plan 中的数字。`Plan::launch` 也可能重算 wave，实验参数必须在重算之后生效，并通过 plan/trace 验证。

Dispatch8、Combine24 和 Dispatch workers14 是编译期常量；它们不是可随意改变的环境变量。QP 个数不等于每时刻的有效 owner 数。改变这些常量需要独立 wheel/JIT 及对应布局审计。

当前 BF16 ring 为4槽，其他路径为2槽，`active_[4]` 与相关 event/UB 布局只支持现有容量。本方案先比较2/4；扩为8需要额外设计和正确性证明，不是直接改一个数。

## 所有变体必须保持的条件

- 512B 包尾调用序号、同 QP 有序发布、接收端 payload 可见性与调用 epoch 不变；不以普通 MTE 包尾替代 HNS 的有序 commit 合同。
- closure 覆盖本机所有生产者和 Dispatch reader，包括无数据的 lane；不得提前清理或复用对端仍可能访问的缓冲。
- HNS 的 reciprocal receive commit 不替代本地 Quiet。源码已把 `RoceFinishOutstanding` 与其他 AIV 的 unpermute 重叠；不能把已存在的重叠当作新优化，或删除 kernel 返回前的生命周期闭合。
- BF16 专家输出、主机内 Top-K 顺序与 FP32 multiply/add 顺序保持一致；最终再转 BF16。
- activation 优先级变化不能阻断 GMM2 所需的 SwiGLU；UB/event 复用前必须消费实际完成事件。

硬件约束的现有实现见 [mega_moe_roce.hpp](../../../../experiments/megamoe/csrc/kernels/mega_moe_ep32/common/mega_moe_roce.hpp#L154-L205)。

## 正式比较与接受标准

固定硬件、模型、weights/input digest、golden 合同、路由、专家摆放、flush、日志级别和 profiler 配置。每次双机 idle gate，使用新的 CASE 和输出目录；记录 wheel/JIT/source/plan，保存所有 rank CSV、退出码和平台日志。每个候选执行至少3组 **A/B/B/A**，A 是本次原始 timer-off 配置，B 每次仅包含一个候选变化。

每轮采集32×30，主要指标仍为第16–30轮逐轮全rank最大值的 p50/p95，并同时报告完整30轮、首轮、均值/CV与慢rank分布。不通过选择最小rank、删除新的异常轮或换统计口径制造收益。

接受条件：各组方向一致，p50 的相对改善中位数至少 **5%**，p95 相对变化中位数不劣化超过 **1%**，A/A 和 B/B 尾部 CV 均不超过 **3%**。5% 对 CASE03 约为 **15.24μs**，候选目标 p50 ≤ **289.52μs**；这只是实验接受门槛，不是收益预测。若对照出现超过3%的 p50 漂移，先补齐稳定性数据再评判。

每个拟接受的变体重新通过全32rank fixed golden、160轮 eager、160轮 replay逐位匹配与8轮交替调用，计数逐项相等、输出 finite，沿用 `golden.compare(diff_thd=0.01, pct_thd=0.05, max_diff=0.1)`。不能用 finite-only 替代 golden，也不能把性能阶段描述为已执行数值对照。验收后将候选组合再作单独A/B，避免把各项收益直接相加。

另设工作负载覆盖任务：BF16 BS24/144、BS128通用档和实际 M13/M15 的 H/I/K、每rank B、物理专家槽、shared权重类型及真实热点。只有观测到实际分支与相应正确性/性能结果后，才能扩展本次结论。
