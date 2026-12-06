# MegaMoE 32p 空泡、瓶颈与实测优化 · 2026-12-06

**是基于实际profiling分析：原版Level1 profiler覆盖32rank×30轮，内部timer另采32rank×3次，优化用关闭timer的A/B/B/A重新测量。** 最明确的启动等待是首个routed tile之前，28个AIC同时等待Dispatch输入就绪，中位数21.856 μs；另有Activation→GMM2输入就绪等待，集中在5/6/2的末波。主机下发间隙很小。首尾存在未覆盖的native shared FP8、combine发送/排空，不能把首尾全部称为硬件空闲。

**实测结论：AB（参考） p50降低0.55%，p95变化-1.20%；BA（参考） p50增加0.16%，p95变化-0.27%。候选未通过完整标准验收，不推荐接入。部分采样平台ERROR不为0，相关数值仅作参考，不能据此确认优化收益；未进入拟接受候选的至少三组重复ABBA及160轮eager/replay加8轮交替验收。原版继续保留。**

## profiler看到的空泡在哪里

| 区域 | 实测 | 解释 |
|---|---:|---|
| 前一ReduceSum结束→MegaMoE开始 | 最大0.023 μs | 32rank正式任务已在设备执行前完成可见主机提交；未显示host launch饿死设备 |
| MegaMoE结束→下一ReduceSum开始 | 最大0.051 μs | 算子之间基本连续 |
| legacy-read清L2 ReduceSum | 尾部每rank均值约190.009 μs | 标准测试额外工作，不计入MegaMoE Duration，不是MegaMoE内部空泡 |
| 头部→首次记录routed GMM | 96份trace中位数59.639 μs | 包含准备、路由、shared FP8等未完整插桩工作；不能全部算作等待 |
| 首次→最后记录routed GMM | 中位数193.338 μs | 主要可见计算与依赖等待窗口 |
| 最后记录routed GMM→kernel结束 | 中位数46.233 μs | 包含shared、combine/closure、unpermute；不能全部算作空泡 |

上表内部阶段取每份trace的本rank时间差再汇总中位数，不能把三个中位数相加作为某次执行，也不将timer-on中位数与timer-off逐轮32rank最大值直接比较。

## 已证实的依赖等待与瓶颈边界

**启动段存在28个AIC共同的Dispatch就绪等待。** 每份trace取每个AIC的首波第一个GMM1_WAIT，并对28个区间求交集：96/96份交集为正，中位数**21.856 μs**，范围15.323–29.178 μs，交集结束不晚于首个已记录routed tile。它明确表示所有AIC同时轮询输入flag；AIV仍可能做Dispatch、激活等工作，因此不表示整颗NPU空闲，也不等于可直接回收的收益。该启动区间不在后面“首tile到末tile”的内部空档统计窗口内。

每份trace选最后完成routed GMM的AIC作为生产者代表，其累计GMM1输入等待中位数为**29.130 μs**，GMM2输入等待为**16.326 μs**，最初input-prep等待为8.244 μs。这些是该核实测的flag就绪等待；不能按core相加或当作全设备可回收时间。等待区间含已有flag轮询及timer记录开销，尤其后续亚微秒等待不能直接解释为纯数据迟到。

按wave拆分，首波GMM1等待中位数28.1525 μs，后两波分别为0.7695/0.1960 μs；末波GMM2等待中位数14.2290 μs，前两波分别1.1460/0.7435 μs。首波Dispatch输入就绪和末波activation就绪是两个不同的优化目标；wave7首先验证后者，未改变首波输入准备实现。

源码中GMM1等待Dispatch输入token数量flag；GMM2等待SwiGLU/quantization准备完成的activation flag。全部96份实际wave坐标都是**5/6/2**。三个repeat的最慢rank代表分别为16, 19, 20，最后一波该AIC的GMM2等待为16.469/17.766/18.305 μs。末波只有2个expert M-group，提出“减少波次边界和稀疏末波能否改善整体耗时”的调度假设，并用下面的ABBA检验。

**计时口径已核实：`AscendTimerTileScope`虽在等待之前创建，`EndWait`会把tile起点覆盖到等待结束处，实际输出的蓝色tile与黄色就绪等待是分离的。** 对全部96份trace的47424个就绪等待槽逐项检查：同core、wave和tile元数据匹配，wait结束等于tile起点，显式等待与输出tile的重叠总时长为0.000 μs。

routed tile窗口内“全AIC没有已记录非等待tile区间覆盖”的最长空档：96份trace中位数为**0.265 μs**，最大5.008 μs；每份trace空档总长的中位数为0.316 μs。没有显示几十微秒的集体tile停顿。tile区间仍含未单独计时的Compute内部停顿和完成通知，未插桩native shared FP8也可能在空档中执行；这不是硬件idle百分比。此处空档计算按首/末tile边界裁剪，保留穿过边界的区间。

Level1的AIC MAC ratio平均31.36%，cube_utilization平均87.90%，两者口径不同，不能据此推算“空泡百分比”或判定总瓶颈为算力/带宽。

尾部的`AIV_FINAL_CROSS_RANK_WAIT`计时覆盖本地epoch/closure、owner排空、commit等待和同步，其中有实际协议工作；未单独测量`SharedFp8Projection`及`CrossExpertCombinePipeline::IssueSlice/Drain`。这些是后续插桩目标，当前证据无法对它们排序。代表AIC只是最后routed GMM生产者，不等于整个kernel的最终关键路径。

## 已执行的优化实验

隔离源码只在BF16 BS96的`Plan::launch`覆盖`mGroupsPerWave=7`，保持相同kernel源码、通信协议、QP、权重、输入、FP32归约次序。现场32rank的wave7 plan已通过同一个集成断言；原版预先运行该断言出现32个wave5→7不匹配，修改后32个通过。候选7/6是根据现场wave7、13个expert M-group和原`WaveGroups`函数推导；本次96份原始timer仅覆盖原版，不将其冒充候选timer数据。

该设置同时停用原wave5专属的“第二波扩为6”和后续`ReverseWaveStart`。因此这是一项完整wave策略实验，不能把收益单独归因于组数或反向调度。独立worktree/venv/JIT存放在`runtime/experiments/mega32-optimize-20261206/wave7-*`，原版保留。

固定输入正确性32/32rank通过CPU golden、finite及token counts：每rank输出96×5120，counts与期望逐项一致，总计576。

### 标准性能A/B/B/A

BF16 BS96/H5120/I2304/E416/K6，native FP8 shared，balanced路由，seed20261029，clamp10；20次预热、30次正式调用；每次256MiB legacy-read清L2，整批前100000×30000 FP32 exp对齐20次；Level1 + PipeUtilization。计时插桩关闭。每轮按各rank本地CSV次序对齐后取32rank最大kernel Duration，再做线性插值分位数。

主指标沿用预先约定的16–30轮；完整30轮和所有3840原始rank样本均保留。

本次完成一组A/B/B/A初筛，另保留一次失败B1重采前的完整960个样本。原[优化计划](MEGA32_OPTIMIZATION_PLAN_20261206.md)要求拟接受候选至少三组重复ABBA、各组方向一致、p50改善中位数≥5%、p95回退中位数≤1%、CV≤3%，对照漂移超3%时补稳定性数据。本次初筛已有平台审计未通过且参考p50未达到5%，因此未进入三组正式接受阶段；不将一组初筛描述为完成全部验收。

| 块 | wave | 尾部p50 μs | 尾部p95 μs | CV | 尾部前7→后8均值漂移 | 第1正式轮 μs | 平台ERROR | 严格采样审计 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | 5 | 307.584 | 314.049 | 1.060% | +0.911% | 2312.570 | 0 | 通过 |
| B1 | 7 | 305.898 | 310.265 | 0.638% | -0.151% | 2187.109 | 8 | 未通过，仅参考 |
| B2 | 7 | 307.785 | 312.520 | 1.026% | -0.522% | 2434.861 | 10 | 未通过，仅参考 |
| A2 | 5 | 307.286 | 313.380 | 1.131% | +0.139% | 1791.256 | 10 | 未通过，仅参考 |

| 块 | 完整30轮p50 μs | p95 μs | 均值 μs | CV |
|---|---:|---:|---:|---:|
| A1 | 307.577 | 316.639 | 374.980 | 95.957% |
| B1 | 307.610 | 311.376 | 370.146 | 91.155% |
| B2 | 307.792 | 313.042 | 378.630 | 100.848% |
| A2 | 308.014 | 316.700 | 357.581 | 74.458% |

AB（参考） p50降低0.55%，p95变化-1.20%；BA（参考） p50增加0.16%，p95变化-0.27%。A2相对A1尾部p50漂移-0.097%。验收门槛在实验前写入计划：AB和BA都要求p50至少降低5%，p95回退不超过1%，且参与块的严格采样审计通过。未通过审计的数值全部标记为参考。不同块的本地round不代表同一次全局请求，不做跨块逐轮配对显著性推断。

## 后续优化方向

1. 波次策略以本次ABBA实测决定是否采用。更细的wave-size扫描需要同时保持或分离原反向GMM2映射，避免把wave大小与producer/consumer分配混为一项。
2. 优先针对约21.86 μs的集体启动等待补Dispatch producer计时，区分首波远端到达、重排、AIV准备与flag发布，再验证提前首波Dispatch启动、ready-first tile选择或缩小发布粒度。wave7只改组边界，未实现这条路径的提前发送/发布，也未采候选timer来确认启动等待变化。保持协议顺序、输入buffer lifetime和数值合同，再以timer-off评价收益。
3. 对GMM1→SwiGLU/quant→GMM2增加同tile关联，优先验证提前处理末波SwiGLU任务及按更小M片消费的可行性。GMM2必须等待它消费的完整K数据，不能提前发布当前就绪flag；若改为按K片流水，需要重新定义对应依赖，并保持FP32求和顺序。
4. 先补shared FP8两次projection及combine owner `IssueSlice/Drain/commit/Quiet`边界，才能判断约46 μs尾部中可重叠部分。不能直接删除closure/Quiet/commit等待，它们维护跨rank结果完整性和buffer复用寿命。

后3项是基于现有证据的后续候选，**尚未实现或测得收益**。

## 验证、身份与证据

表中四个采样块的128份原始CSV各30个MegaMoE和30个ReduceSum：Decimal验证单device/stream、串行交替、无重叠，并与保存的32×30数组逐项一致。每块两机runner/supervisor均退出0，运行前后各16卡空闲，端口释放；平台ERROR及严格审计结果按块列在表中。

首次B1虽两机runner退出0且32×30采样完整，但平台日志出现6条`DmsGetEventPara/DmsGetFaultEvent ret=87`，未通过既定ERROR=0标准，**不纳入表中四块对照**。新的`abba_b1_retry01`复测再次出现8条同类错误，该块保留在表中但仅作参考。两次原始archive和失败审计完整保留，未降低日志级别或放宽门槛；随后完成B2和A2并逐块报告审计。

原始上下文把错误定位在`MSVP_Diagnostic`启动、`dsmi_read_fault_event`故障事件读取及profiler通道初始化附近，并非已证实的MegaMoE算子异常或进程退出报错。具体驱动根因仍未确认，不能称其无害，也不能归因于候选代码。见[首次B1上下文](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_b1/driver_error_context.json)、[复测上下文](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_b1_retry01/driver_error_context.json)。排除/参考标记依据是既定平台检查，不是延迟高低。

**回切原版A2同样出现10条此类错误，B2也为10条。** 当前证据不支持将其归因于wave7；原版和候选的这些采样都按相同标准标记为未通过。见[B2上下文](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_b2/driver_error_context.json)、[原版A2上下文](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_a2/driver_error_context.json)。只有原版A1在本组中满足ERROR=0，因此本次没有形成可用于正式验收的完整ABBA。

最终两机原版HEAD仍为`2a8d38c1ba47dfa31740e9908367f03a80975814`，源码diff为空，原版core/扩展/入口/JIT hash与A1一致；ubx1原有未跟踪的`deep_ep/_kernel_src`保留，ubx2工作树干净。候选wheel两机同SHA，timer=false，构建/安装身份检查未初始化NPU。四块实际执行的JIT kernel二进制SHA完全一致，为`e1d74390ad8119f3cbe59fd448cd883cc8476418b24d3baefccf86611bbd1317`；变化来自host传入的wave策略。

`deepep_env.sh`原SHA保持`bdd991049ae57ca0915186351e80b05969aa48329ee816ccb99f5551b20d0381`。测试只在私有mount namespace使用兼容XML（`05ad9d…`），最终两机全局XML仍为原`07cd5d…`，未替换全局拓扑。

覆盖范围限于合成balanced BS96。尾部每块只有15个max-rank样本，p95不等于生产尾延迟；未做Level1计数器开销对照，也不能由本次数据外推真实模型热点、其它shape、部署API耗时。

证据、实验脚本与交付文件：

- [阶段时间轴PNG](MEGA32_STAGE_TIMELINE_20261206.png)、[SVG](MEGA32_STAGE_TIMELINE_20261206.svg)、[代表trace事件CSV](MEGA32_STAGE_TIMELINE_20261206.csv)。
- [96份trace按wave的等待分布PNG](MEGA32_WAIT_BREAKDOWN_20261206.png)、[SVG](MEGA32_WAIT_BREAKDOWN_20261206.svg)、[576个rank/wave/family等待样本CSV](MEGA32_WAIT_BREAKDOWN_20261206.csv)。
- [28个AIC首波共同等待的96份CSV](MEGA32_COLLECTIVE_FIRST_WAIT_20261206.csv)、[原始区间与交集JSON](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/timer01/decoded/collective_first_wait.json)。
- [ABBA图表PNG](MEGA32_OPTIMIZATION_ABBA_20261206.png)、[SVG](MEGA32_OPTIMIZATION_ABBA_20261206.svg)、[3840原始样本CSV](MEGA32_OPTIMIZATION_ABBA_20261206.csv)、[120个max-rank轮样本CSV](MEGA32_OPTIMIZATION_ABBA_ROUNDS_20261206.csv)、[ABBA JSON](MEGA32_OPTIMIZATION_ABBA_20261206.json)。
- [结构化分析JSON](MEGA32_BOTTLENECK_ANALYSIS_20261206.json)、[构建、patch、身份与最终环境证据](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/build/)。
- [原版96份timer解析](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/timer01/decoded/)、[候选正确性](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/wave7/fixed_audit.json)、[A1](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_a1/perf_audit.json)、[B1复测严格未通过](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_b1_retry01/perf_audit.json)、[B2](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_b2/perf_audit.json)、[A2](MEGA32_OPTIMIZATION_ARTIFACTS_20261206/abba_a2/perf_audit.json)。
- [实际timer的等待分离语义](../../../../experiments/megamoe/csrc/kernels/mega_moe_common/common/ascend_timer_v2_device.hpp)。
- [GMM1输入就绪源码](../../../../experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp)、[GMM2输入就绪源码](../../../../experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp)、[wave策略源码](../../../../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp)、[shared/closure源码](../../../../experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp)。
