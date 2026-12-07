# MegaMoE EP32 原始硬件 profiling（2026-12-07）

本目录保存两机32rank的128份完整torch_npu/Ascend profiler采集。归档保留全部原始采样、SQLite数据库、JSON、CSV和profiler自身日志；逐文件SHA-256校验确认归档中的文件与本地源文件字节一致。本次操作整理已有采集，没有重新启动NPU采样。

| 组别 | 采集配置 | rank与轮次 | 平台审计 | 完整原始目录 |
| --- | --- | --- | --- | --- |
| original_perf | 原版timer-off | 32 rank × 30轮 | 整组12条ERROR，未通过 | [original_perf.tar.gz](raw/original_perf.tar.gz) |
| diagnostic_off | 诊断版timer-on，off模式 | 32 rank × 30轮 | 整组14条ERROR，未通过 | [diagnostic_off.tar.gz](raw/diagnostic_off.tar.gz) |
| diagnostic_span | 诊断版timer-on，span模式 | 32 rank × 30轮 | 整组14条ERROR，未通过 | [diagnostic_span.tar.gz](raw/diagnostic_span.tar.gz) |
| diagnostic_causal | 诊断版timer-on，causal模式 | 32 rank × 30轮 | 整组14条ERROR，未通过 | [diagnostic_causal.tar.gz](raw/diagnostic_causal.tar.gz) |

诊断组的14条ERROR来自同一次fixed采集，三个模式共享该整组审计结果。原版perf的12条ERROR来自原版perf采集。所有组只能提供诊断参考，读者不能把这些数据作为优化验收通过的证据。

采集器使用Level1、AiCMetrics.PipeUtilization、Text导出、profile_memory=True、l2_cache=False、data_simplification=False。原版源码身份为`2a8d38c1ba47dfa31740e9908367f03a80975814`。采集器只选择`mega_moe_jit`，每次调用使用28 AIC和56 AIV。

用户可以在[exports](exports/)按组别和rank直接查看未经修改的`kernel_details.csv`和`op_summary.csv`。这两个CSV的源字段通过逐调用核对。用户可以用[CAPTURE_INDEX.json](CAPTURE_INDEX.json)找到每个rank在完整归档中的原始路径，也可以用[SOURCE_FILE_MANIFEST.json](SOURCE_FILE_MANIFEST.json)核对全部原始文件的SHA-256。

用户可以用下面的命令解压完整目录。归档中的路径保留原case、node、rank和profiler层级；原始文件保留采集时的机器元数据。

```bash
mkdir -p extracted
tar -xzf raw/original_perf.tar.gz -C extracted
tar -xzf raw/diagnostic_off.tar.gz -C extracted
tar -xzf raw/diagnostic_span.tar.gz -C extracted
tar -xzf raw/diagnostic_causal.tar.gz -C extracted
```

本报告以原版timer-off的第16—30轮为主要统计，共480个kernel样本。统计器先按各rank自己的Start Time排序，再选择轮次；统计器没有相减不同rank的设备时钟。

原版kernel的全rank样本平均Duration为**300.520 μs**。统计器逐轮取32rank最大Duration后，得到p50 **304.567 μs**和p95 **312.489 μs**。平均样本耗时与逐轮最慢rank耗时使用不同统计口径。

| 流水线 | PMU平均指令耗时（μs） | 相对kernel Duration | 相对所属AIC/AIV理论执行时间 |
| --- | ---: | ---: | ---: |
| AIC MAC | 94.396 | 31.41% | 31.45% |
| AIC Scalar | 140.929 | 46.90% | 46.95% |
| AIC MTE1 | 89.957 | 29.93% | 29.97% |
| AIC MTE2 | 89.391 | 29.75% | 29.78% |
| AIC MTE3 | 0.001 | 0.00% | 0.00% |
| AIC FIX | 35.971 | 11.97% | 11.98% |
| AIV Vector | 48.394 | 16.10% | 16.48% |
| AIV Scalar | 108.420 | 36.08% | 36.92% |
| AIV MTE2 | 129.955 | 43.24% | 44.26% |
| AIV MTE3 | 78.448 | 26.10% | 26.72% |

Profiler导出的AIC理论执行时间平均为300.187 μs，AIV理论执行时间平均为293.644 μs。这两个字段描述各自全部Block同时调度、执行时间相同情况下的理论执行时间；这两个字段不等于纯计算忙碌时间。

表中的相对kernel占比使用`Σ流水线指令耗时 / Σkernel Duration`。所属AIC/AIV占比使用`Σ流水线指令耗时 / Σ所属理论执行时间`。[PMU_SUMMARY.json](PMU_SUMMARY.json)同时保留导出ratio的均值；原始ratio使用该流水线周期数除以所属AIC/AIV的total_cycles，导出精度会造成小幅舍入差异。

各流水线能够重叠执行，因此读者不能把表中的占比相加，也不能把AIC和AIV画成互斥的耗时分块。MTE1搬运L1到L0A/L0B数据，MTE2搬运DDR到核内数据，MTE3搬运核内到DDR数据，FIX搬运L0C结果。MTE指标描述搬运指令执行，MTE2占比不等于跨机RoCE耗时。PMU均值不能单独识别关键核、等待来源或网络瓶颈。

![各流水线相对kernel的独立占比](PMU_PIPELINES.png)

[PMU_SAMPLES.csv](PMU_SAMPLES.csv)保存全部3840个kernel样本和源CSV行号。[PMU_TAIL15_SUMMARY.csv](PMU_TAIL15_SUMMARY.csv)保存四组的后15轮统计。[PMU_SUMMARY.json](PMU_SUMMARY.json)还保存前15轮、全部30轮、每rank、每节点和逐轮最慢rank统计。[provenance](provenance/)保存原始审计与采集说明。

CANN官方字段定义见[AI Core与AI Vector指标说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0067.html)。该文档用于解释字段语义；本报告中的数值全部来自归档内的实测CSV。
