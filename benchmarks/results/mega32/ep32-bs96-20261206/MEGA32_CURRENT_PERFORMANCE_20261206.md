# 当前 MegaMoE 32p 标准性能测试 · 2026-12-06

**本轮已完成并验收：32/32 rank，960个MegaMoE正式样本。** BF16 BS96，第16–30轮逐轮取全32rank最大kernel Duration，**p50 304.578μs，p95 313.315μs**，均值305.889μs，CV 1.240%。

| 轮次范围 | 每rank正式样本 | 最大rank轮样本 | p50 μs | p95 μs | 均值 μs | 最小 / 最大 μs | CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部1–30 | 30 | 30 | 305.326 | 315.436 | 362.041 | 300.536 / 1981.618 | 83.076% |
| 预先约定尾部16–30 | 15 | 15 | 304.578 | 313.315 | 305.889 | 300.536 / 313.883 | 1.240% |

第1正式轮的全rank最大值为1981.618μs，最慢rank6，完整保留。尾部前7轮与后8轮均值变化-1.316%。本轮主指标与此前CASE03相比，p50变化-0.058%，p95变化+2.018%；前次尾部p50/p95为304.756/307.1184μs。这里报告一份新的独立采样及历史对照。

| 节点（逐轮本节点16rank最大值，尾部） | p50 μs | p95 μs | 均值 μs |
|---|---:|---:|---:|
| ubx1 | 302.524 | 311.875 | 303.985 |
| ubx2 | 302.513 | 308.603 | 303.231 |

尾部均值最高为rank1，301.383μs。逐轮最慢rank频率：{"7": 1, "17": 3, "3": 2, "20": 1, "9": 1, "28": 1, "24": 1, "29": 1, "10": 1, "23": 1, "4": 1, "13": 1}。这与“逐轮取最大值”的主指标是不同统计量。

## 标准配置与运行

依据仓库[EP32基线交接说明](../../../../on-device/EP32_BASELINE_PROMPT.md)：两机各16rank；H5120、I2304、416个FP4 routed专家，每rank13个，Top-K6；1个native FP8 shared；balanced路由、seed20261029、activation clamp10。

timer-off，20次forward预热，30次正式采样。每调用前256MiB legacy-read ReduceSum清L2；整批前100000×30000的FP32 exp对齐20次。NPU profiler Level1、PipeUtilization。每轮按各rank本地CSV次序对齐，汇总32rank最大Duration，用线性插值计算p50/p95，不跨rank相减绝对时间戳。flush/exp/初始化/host提交均不计入这里的MegaMoE kernel Duration。

本轮CASE：`ep32_bs96_baseline_20261206_05`。

两机实际执行相同入口和参数，node rank分别0/1：

```bash
python -m torch.distributed.run --nnodes=2 --nproc-per-node=16 \
  --node-rank="$NODE_RANK" --master-addr="$NODE0_DATA_ADDR" --master-port=29701 \
  --max-restarts=0 <本轮隔离包装>/baseline_timeout_600.py \
  perf --input bf16 --bs 96 --experts 416 --out <本轮CASE>/perf
```

隔离包装调用原`check_ep32_replay.py`，只沿用既有SHMEM初始化超时与观察日志、修正CSV绝对时间戳float精度校验。原解析器继续检查样本数/重复/有限正Duration；Decimal精确验证每rank30组ReduceSum/MegaMoE交替、单device/stream、严格无重叠。算子、输入、权重、Duration和原测试入口未改动。任务私有只读XML视图沿用已验证版本。

## 身份、正确性与验收

源码HEAD `2a8d38c1ba47dfa31740e9908367f03a80975814`，两机源码diff为空。加载的core、MegaMoE扩展、SHMEM、JIT和测试入口散列均与此前已通过fixed/eager/replay的版本一致；全部rank的现场plan为Combine protocol5、Dispatch QP8、Combine QP24、wave5、BF16 decode active。

两机Python/torch/torch_npu及完整build manifest保存在[JSON](MEGA32_CURRENT_PERFORMANCE_20261206.json)。当前torch为2.12.0+cpu，torch_npu为2.12.0.post3.dev20261111。CANN 9.2.0，SHMEM backend HNS_1825，HNS PI-on-chip1、SGID1。

本轮为性能阶段，未另做golden数值对照。同版本此前全32rank fixed、160轮eager、160轮replay及8轮交替调用已通过，首次golden超阈值元素0，最大mixed error 0.000152587890625；证据位于`attempt_02`。

本轮全部32份原始CSV已复核：各30次MegaMoE及30次ReduceSum，串行交替且与all_32x30_us逐项一致。两机runner/supervisor均退出0，运行前后各16卡空闲，29701/29702/29703端口释放，JIT散列不变。

完整平台日志593个文件、5,887,847,062字节，ERROR 0行、WARNING 7,064,320行。完整归档已校验SHA-256，原始日志保存在证据目录。

本次结果只覆盖合成balanced BS96；不能外推为真实模型热点、其他shape或部署API延迟。Level1计数器开销未作独立对照；尾部p95仅有15个跨rank最大轮样本。

交付：[原始960样本CSV](MEGA32_CURRENT_PERFORMANCE_20261206.csv)、[结构化结果JSON](MEGA32_CURRENT_PERFORMANCE_20261206.json)、[图表PNG](MEGA32_CURRENT_PERFORMANCE_20261206.png)、[SVG](MEGA32_CURRENT_PERFORMANCE_20261206.svg)。原始证据：[attempt_05](EP32_BASELINE_ARTIFACTS_20261206/attempt_05/)。
