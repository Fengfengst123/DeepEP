# EP32 case3 / case4 Dispatch 后续实验

从 `2a8d38c1` 原版 A 分别试验。默认用 HNS_1825 通用 relay、case3/4、Top-K8、shared=0、28 AIC / 56 AIV 和 BF16 balanced。先取同一调用的慢 rank 证据。每个 B 保留分支命中计数、固定输入逐位对照、CPU golden 和专家 counts，再用 timer-off ABBA 判断端到端收益。

## BS1/8 跳过空 Dispatch 的 prefix reload

当空分片占用关键 AIV1 时，在 `DispatchNextExpertSlice` 的命中分支移除提前做的 reload，并显式传入按需 reload 模式。`DispatchTokenRange` 原有 `ownedRange.count` 检查之后、首次读 prefix 之前执行该模式。复用裁剪和分核逻辑。 [调度入口](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp#L194-L265) · [分核入口](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L916-L958)

```text
调用方照常规划 slice、轮转 job、ProgressGatewayHint
执行方按 maxOutputSize 裁剪，用 GetRotatedBalancedTokenRange 求 ownedRange
ownedRange 为空则返回给调用方，调用方仍提交 range.end 和 endGroups
非空则 reload 当前专家 prefix，再发原目标行，退役数据/scale/meta 后发 ready
```

单独采 reload 起止和空/非空次数。现有 `AIV_DISPATCH` 起点晚于 reload。关联首末 `PublishGmm1TileReady`、首 GMM1 和 rank-max。先 BS8，再测 BS1。诊断版可显式开启 BS32 和 BS256，检查非空路径开销。若关键 tile 和端到端均未前移，停止此版本。

## BS1/8 的跨机元数据和单行 lane

先比较 leader 本机 relay 结束、远端元数据尾标首次可见、`MetaReady` 和最后一个远端 relay 完成。单独诊断时让空闲 AIV1 提前只读尾标，原版 g1 完成本机 relay 后才开始探测。同一轮只做下面一项。 [元数据与 lane](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L97-L114) · [leader 与 lane 尾探测](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp#L252-L325) · [行尾探测](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L436-L475)

- **提前发布 MetaReady**。若远端尾标先于 leader 完成本机 relay，在 `GatherAndPostHierarchicalDispatch` 的通用分支、AIV1 提前返回之前加入 g8 AIV1。命中时它接替 g1 的 marker 等待和发布，使用原 wait 的空 scratch，不消费 CQ。记录最慢 relay、输入屏障和首 Dispatch。若 marker 晚到或 helper 成为新慢核，停止。

  ```text
  g8 AIV1 (job 17) → RoceWaitCommit(marker, epoch, gateway) → 独占发布 MetaReady
  g1 AIV0 → 本机 relay → WaitHierarchicalLocalSignal(MetaReady) → 原 plan → 远端 relay
  ```

- **单行 lane 尾**。若 GMM1 等 Dispatch 而完整 payload 已在网关，在 `ReadyDispatchRows` 保留既有 gateway hint，另试 HNS 单行 lane。先核实整个 lane 属于同一有序 HNS Write，SDK 分片及 SO 覆盖整行。记录首末包观测、探测次数、行 ready 和 A-ready。若尾标匹配时任一前包未齐，或关键 A-ready 未前移，停止。

  ```text
  lane = BS1 ? 7 : token                # BS1 只有 QP8 非空，BS8 每 lane 一行
  若 [begin,end) 恰为 [token,token+1)：读本机同位 gateway 的 relayBase+end*packets*512-32
  取尾标 uint32，匹配完整设备 epoch 且完成 MTE2 acquire 才放行
  非目标 lane 仍走全包探测
  ```

## case4 BS8 的 W1 L2 hint

仅在慢 AIC 等 W1 的 B-ready 时试。由 `RunGmm1CatlassTiles` 透传试验开关至 `CatlassGmm1::UpdateProblem`，沿用原 `DequantizeWeight → Tensor(..., bypassWeight_)`。 [GMM1 调用](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp#L805-L822) · [缓存门控](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/mega_moe_grouped_matmul.hpp#L143-L167)

```text
bypassWeight = 原门控 || (实验开启 && case4 EP32 BS8 && !down && !shared &&
                          config.k==4096 && config.n==3072 && config.m<=128)
```

在 `ProcessL1Nz` 采 packed W1 MTE2 issue/retire、L1 B 空槽及 B-ready，在 `block_mmad_a8w4.hpp` 采 AIC B-wait 与 A/scale 就绪。保持 W2、K 窗、wave、权重格式，用同轮 Dispatch 和可用 HBM/L2 计数复核。若关键核主要等 A/scale 或空槽，或 W1 变快而 B-ready 与端到端未前移，停止。 [生产端](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_prologue_a8w4.hpp#L223-L266) · [消费端](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_mmad_a8w4.hpp#L427-L453)

## 已就绪 Mesh / UBSW 数据的交错搬运

在 `IssueDispatchRow` 按现场 rank→物理卡→Mesh 映射归类真实读端。机内直接读 source 卡，跨机从本机同位 gateway 卡读。先采本卡/同 Mesh/跨 Mesh 的字节、ready、MTE2 issue/retire、MTE3 retire 和 GMM1 tile ready。 [实读地址](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L289-L327) · [source-rank 拆段](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp#L761-L815)

```text
在 FlushDispatchRouteBatch / SubmitDispatchProbe 将已就绪行的 (source, route, destination) 复制进有界队列
接受 deferred 行时照常记录 delivered，等待行继续原探测
交错挑同 Mesh 和跨 Mesh 行提交原环。队满则先发出旧条目
离开 FinishDispatchSources 前排空队列和原 DMA 环，之后才发布 ready
```

只有确认两类数据同时已就绪、发生队列互阻且通路可并发才做 B。若慢行时间花在 RoCE 到达或共用端口已经限速，停止。保持 8 条 Dispatch QP / 16 个 Combine owner 和目标行布局。

## V / R 诊断落点

- **V 对 A**。在 `GatherAndPostHierarchicalDispatch` 的 g1 AIV0 标记本机 relay 完毕、marker acquire、`MetaReady`、plan 起止（V 等到 MTE3 retire）、本核远端 relay 完毕。采 V 的路径状态及 `RailItemsPerBatch`。另一次调用读取 A/V plan 的有效 count、mask、升序 token 列表逐字比较，覆盖末包、全本机、全对端、混合与连续 epoch。
- **R 对 A**。在 `InitializeHierarchicalReducedCombine` 首次完成时记录 lane 区间、有效 token 数、`expectedRows`、初始化耗时与初始 mask。跨 owner 合并后按 token 与 A 对照。记录每 lane 首末行 ready、末 PUT、commit acquire、Quiet，覆盖空 owner。通用路径保留本机 producer barrier 和所有 lane acquire 后的 `SyncAll<true>`。 [初始化入口](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp#L66-L94) · [完成边界](https://github.com/Fengfengst123/DeepEP/blob/2a8d38c1/experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp#L1371-L1455)

统一按 `(rank, epoch, g/sub, expert, row/token, QP)` 对齐实际生产/消费，报告末 relay → input barrier → 首 Dispatch → 首 GMM1 → kernel end。设备诊断只在独立调用记录状态转折，保存未裁剪原始数据。
