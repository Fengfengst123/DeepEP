# EP32 case3/4 Combine 后续实验

基线 `2a8d38c1`。各版本独立从 A 起步。先按任务书采原版的末批 FIX、AIV1 写回和网关时间，再选择实验。

## 整行协作

**落点**

在 `mega_moe_wave_a8w4.hpp` 的 `TryRunReadyCombine` 筛行，工位 16–27 的 AIV0 在 `ProcessMoeExpertStages` 的 `gmm1CatlassContext_.End(true)` 之后、export 之前写回。显式启用 AIV0 的 Combine UB 初始化。

```text
按本轮 metadata 筛选预先指定的尾批同机行
按 (expert, slice, globalRow) 确定唯一 helper，AIV1 跳过这些行
helper 等原 slice ready，按原 BF16 整行地址写回
helper 退役全部 MTE3，进入原 export 屏障
```

case3/4 BS256 各取一调用，记录选中行归属、helper 的 prologue 退役、ready→issue→retire、末核到 export。case3 rank 0 的末专家 `[26,32)` 可作采样点。若 helper 较晚到，则缩小委托范围后独立复测。用混合、偏斜路由和连续调用检查每行仅写一次。AIV1 和 helper 复算同一委托规则，helper 不操作 QP。

## 同机两段与网关两段

**落点**

在 `mega_moe_gmm2_combine.hpp` 的 `Gmm2AicMmadA8W4` 现有 FIX 完成点发布分段计数，按 workspace 规则为每个 `(expert,M-group,segment)` 独立分配和复位。在 `TryRunReadyCombine`、`CrossExpertCombinePipeline::IssueSlice` 处理已就绪行段。

```text
发布端：每个相交 N256 tile 完成 FIX → 给该段计数一次
发送端：保留 SwiGLU / Dispatch 优先级，探测实际覆盖 tile 数
同机目标：按 (token*K+topk)*H+n0 写 BF16，两个行段只各写一次
跨机来源：同机分段实验待两段齐后，继续走原网关整行发送
```

先限定单 M-group slice。dense 按 N256 对齐，case3 用 1792/2048 列，case4 用 2048/2048 列。记录首段 ready、整行 ready、两个 MTE3 retire 和末个 export。每次离开 Combine 去复用 UB 前排空行环。若两段的 ready 时间接近，优先比较整行方案。

**网关版本落点**

在 `SendWaveCombineToken` 的 packet 分支调用包段打包。旧布局第 8 包后切（4064 B / 2032 列），case3 8+8 包、case4 8+9 包。每个 512 B 包归一个写入者，覆盖列 1792–2047 的 tile 同时计入两段。先只改写入，网关沿用原整行扫描和 PUT。

```text
网关 AIV0 腾出 UB 后，负责该 token 的 QP owner 探测选中 Top-K 的全部段包
段齐则按原 slot 顺序独立做 BF16→FP32、首乘积起始、分离 Mul/Add
两段分写 dense partial GM，均 MTE3 退役后发一条原整行 PUT
host 屏障后发原 lane commit，接收 acquire，发送端 Quiet 后释放各源槽
```

在 `GatewayCombinePacketReadyMask`、`TryProgressHierarchicalReducedCombine`、`ReduceAndPostHierarchicalToken` 加分段进度。标记用当轮设备 epoch，每个选中包都要验。保留空 lane commit 和源端原 FP32 合并、BF16 舍入。测首段所有选中行到齐至末段到齐、owner 可用、末 PUT/commit/Quiet。用乱序或迟到包、旧 epoch、重放和混合路由做逐位对照。若另试自然列边界，case3 8+9 包、case4 9+9 包，需将新 stride 绑定 Plan/arena 并由双方按段解包。双 PUT 独立测，旧布局的第二段 FP32 偏移 8128 B 需先验 HNS 分片和 SQ/CQ。

## GMM2 直出配对 AIV1 UB

**落点**

在 `Gmm2AicMmadA8W4` 调用的 CATLASS `Compute` 接入独立 UB 目的地，参考 `block_mmad_a8w4.hpp` 的 FIX→AIV1 通路。在 `ProcessAiv1PriorityStages` 消费，按 `CombineTokenRange` 的 N256 片段几何写到同机稠密目标。

```text
AIV1 根据本轮 metadata 授予确切 (expert,M,N) tile 的空闲槽 credit
AIC：全同机短 tile 且有 credit → FIX 成同样 BF16 到配对 UB
AIC：否则 FIX 到 GM。发布该 tile 的实际落点和就绪序号
AIV1：按发布落点消费且每段只写一次，MTE3 retire 后归还 UB credit
```

先用 case4 原 balanced BS1 的同机单行 tile，或另建全同机短 tile 诊断。用相同 N256 投递粒度的 GM 版本做对照，并保留整行 A。先证实 UB 区间及 cross-core event 与 SwiGLU/Dispatch 的活跃区分离，验证 credit 命中和忙槽回退。记录 FIX→issue→retire、逻辑 GM 字节和 SwiGLU 等待。三类实验都需固定输入逐位对照，再以 timer-off ABBA 判断慢 rank 的端到端收益。

## F 将全远端 token 在网关舍入为 BF16

**落点与触发**

网关在 `mega_moe_hierarchical_reduce.hpp::ReduceAndPostHierarchicalToken` 的 FP32 归约结束后分流。源端在 `mega_moe_unpermute.hpp::AccumulateHierarchicalReducedToken` 复用本轮路由 ID 检查，将 BF16 直通决定传给 `ProcessTokenUnpermuteBatch`。部署时两端同时启用，仅覆盖通用闭环、BF16 输出且 `shared=0`。每个 slot 均须满足 `0 <= id < totalExperts` 且目标为源卡的对端主机。网关经本轮已认证路由生成的远端 mask 等于全 K mask，与源卡按相同规范化 ID 规则复算的结果一致。若 int64 输入允许越界值，先确保非法值在 rail 打包时保留为无效标记，低 32 位截断可能把它误判为合法。任一无效 slot 或混合 token 走原 FP32 路径。

```text
offset = token * H * sizeof(float)  // 两端槽间距 H×4
网关：按原 Top-K 顺序完成 FP32 sum，退役两个 BF16 输入槽的使用
若全远端：Cast(已退役的 BF16 输入槽, sum, CAST_RINT, H)
            V→MTE3 写发送槽前 H×2 字节 → MTE3→S → 原 QP PUT H×2
否则：原 FP32 写回与 PUT H×4
源端：原 commit acquire 和输出屏障后，若全远端
      等前一 token 的输出 MTE3 退役 → MTE2 读槽前 H×2 字节
      等 MTE2→MTE3 → 按原输出坐标写回，补齐输出槽事件后才复用
```

源端 BF16 直通分支跳过 FP32 局部累加与再次 cast。直通沿用原 `MTE3_V` 输出槽事件，在其后补 `V_MTE2` 将顺序传给 MTE2，并使用与 BF16 输入行环错开的事件。发送槽保持到 Quiet，保留空 lane commit。逐位核对舍入中点、负零与边界值，并让纯本机、全远端、混合及有无效 slot 的 token 同 QP 交错，核对两端每 token 格式决定、实际字节和下一轮复用。

## GMM2 逐 tile FIX 等待

**落点与触发**

先在 `mega_moe_gmm2_combine.hpp::Gmm2AicMmadA8W4` 逐 tile `FIX_S`、`NotifyTokenCombineSliceReady` 发布前 `FIX_S`、`mega_moe_grouped_matmul.hpp::A8W4MatmulPipeline::Cube::End` 退出 drain 分别计时。若逐 tile 等待拖住后继，只在 case3/4 通用 EP32、GM 输出、整行 `TokenCombine` 分支试 B，保留原逐 tile 通知和分段 ready 版本。

```text
AIC 计算本核的所有 tile，保留 CATLASS UnitFlag 和 L0C 复用依赖
B 跳过该分支逐 tile 的 FIX_S 等待，临时 CATLASS 退出 drain 保留
本核有实际 tile → 按原 FIX_S 完成并确认 BF16 输出可见 → slice ready AtomicAdd 一次
AIV1 到原 producer 门限才读 GM，保留原行环和闭环
```

先核查 `block_mmad_a8w4.hpp` 的 UnitFlag 或 `FIX_M` 在下一块复用 L0C 前已提供所需依赖。常规路径的临时对象可能先于发布 drain，所以同时测实际下一 tile、slice ready 与最后写回的前移。BS128/256 balanced 每核每 slice 至多一个 tile，再用支持的偏斜多 M-group、空核与末短 slice 覆盖复用边界。固定输入逐位对照，并以 timer-off ABBA 判定。
