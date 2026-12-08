# EP32 case3 / case4 上机执行包

> 给上机 Agent 的首轮任务是在两台 16 卡 Ascend 950PR 上按第 1–4 节执行。先跑 case3 BS256 的 A/V，再用独立 A 跑 R，随后复测 case4。每个候选先过 32 rank 逐位、Golden 和 ACLGraph 校验，再跑 A/B/B/A。保留两端原始目录。遇到失败，记录第一处错误、命令和日志路径，修复后换新 run ID。首轮到此交付，后续按实测的慢段选 W、G 或第 5 节中的实验。

实验从 `2a8d38c1ba47dfa31740e9908367f03a80975814` 检出算子源码。原归档用 case3 H3840 / I1280 / 384 专家，case4 H4096 / I1536 / 640 专家。两者都是 Top-K8、W4A8、shared=0、通用 EP32 MTE+RoCE 路径。主对照为 BF16 输入、balanced 路由，seed 20261207，arena 256，20 次预热、30 次计时和 256 MiB legacy-read L2 冲刷。[优化任务书](../../benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/OPTIMIZATION_PLAN.md)

| 版本 | 已提供的源码补丁 | 首轮选择 |
|---|---|---|
| A | 基线源码 | 两个 case 先跑 BS256，后续补 BS128 |
| V | g1 AIV0 批读远端路由、生成同格式 compact plan | 两个 case 先 BS256，再 BS128，BS32 检查门限 |
| R | 将前台建表移到 16 个 Combine owner 各自首次读表 | 两个 case 的 BF16 BS128/256，独立与 A 比 |
| W | AIV1 一次取一批行的投递地址，沿用原 BF16 行写回 | BF16 BS128/256，先确认末批完整行确实压在 AIV1 |
| G | case4 BF16 BS8 的 GMM wave 5→7 | 单独测 case4 BS8，先看波间间隙及权重供数 |
| V+W / R+W | 构建脚本可组合路由与写回补丁 | 完成 V/R 和 W 的独立 A/B 后，从 V/R 中选一个，与 A、X、W 的结果配对比较 |

每个变体用一份 timer-off wheel 做正确性和正式计时。诊断单独构建 timer-on wheel。空 Dispatch、MetaReady、W1 L2、Mesh/UBSW 的落点和伪代码见 [DISPATCH_FOLLOWUPS.md](DISPATCH_FOLLOWUPS.md)。AIV0 分担末批整行、分两段、GMM2 直出 UB、F 和 FIX 等待见 [COMBINE_FOLLOWUPS.md](COMBINE_FOLLOWUPS.md)。其中可借鉴 CANN !15519 的是缓冲回收与写回交接的组织方式，case3/4 的 patch 按 DeepEP 的 MTE+RoCE 协议实现。[CANN !15519 的源码对照](../../benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/OPTIMIZATION_PLAN.md#6-cann-15519-可以借用的做法)

## 1. 两端准备

新机器可以只检出执行包，构建脚本随后会取固定基线源码。

```bash
git clone --filter=blob:none --sparse --branch results/mega32-profiling-20261206 \
  https://github.com/Fengfengst123/DeepEP.git DeepEP-results
git -C DeepEP-results sparse-checkout set --no-cone \
  '/on-device/' \
  '/benchmarks/results/mega32/ep32-case3-case4-20261207-baseline-stage-timing/OPTIMIZATION_PLAN.md'
```

在已经可以运行 torch_npu 的 Linux 环境使用 Python ≥3.11。两端加载同一 CANN 9.2.0 和相同驱动、固件、Torch、torch_npu、NumPy。使用现场已验证的 SHMEM HNS_1825 SDK、PI 模式、两机互联和 SGID。选择有足够空间的本地盘保存源码、wheel、JIT、Golden 和 profiler。先在两端执行 `npu-smi info`，确认各 16 张 Ascend950PR、健康均为 OK 且没有运行进程。固定两端可见卡的顺序和设备时钟。启动器会再次核对本机健康和空闲。

在两个节点的 Bash 都填好下面这些现场值。`SUITE`、`WORK`、`BASE_PY` 可以各用本机的路径。DeepJIT 会拼接 BiSheng 命令，选无空格的 `WORK` 和 CANN 路径。两个地址都填 node0 的实际地址。两个端口基址各留四个连续空闲端口，两个区间互不重叠，两端填写相同值。

```bash
export SUITE=/path/to/DeepEP-results/on-device/ep32-case34
export WORK=/path/to/local-disk/ep32-case34
export BASE_PY=/path/to/npu-python/bin/python
export MASTER_ADDR='替换为node0的torchrun地址'
export DATA_ADDR='替换为node0的SHMEM数据网IPv4'
export TORCH_PORT='替换为torchrun端口基址'
export SHMEM_PORT='替换为SHMEM端口基址'
# node0 设 0，node1 设 1。
export NODE_RANK=0
mkdir -p "$WORK"

# 每轮两端设成相同值。R 另起一轮，前缀也要随 case、候选和 BS 更新。
CASE=case3
CANDIDATE=V
BS=256
PREFIX=case3-v-bs256-g1
```

将带引号的示例值替换为现场值。`BASE_PY` 选已经安装 Torch 和 torch_npu 的系统 Python 或 Conda Python。若现场只有一个装好依赖的 venv，需要给新实验 venv 安装相同的框架 wheel。若复用已验证的 SDK 和 CATLASS 源码，在构建机设置各自的绝对路径 `SHMEM_ROOT` 和 `CATLASS_ROOT`。A 若构建了仓内 SHMEM，候选会复用 A 的 SDK。构建仓内 SDK 时按现场设置 `DEEPEP_HNS_1825_PI_ON_CHIP`，归档跑法为 1。若现场确认用 SGID 3，构建时设置 `DEEPEP_HNS_1825_SGID_INDEX=3`。在控制机可以用普通 Python 汇总，启动与 Golden 命令使用实验 venv。

## 2. 构建各版本

在一台 950PR Linux 主机构建。将每个输出目录里的 **同一份 wheel 和 `build.json`** 复制到另一台主机，也保留构建机的 `source.patch` 和 `build.log`。A 与候选各构建一次，切换 case 可复用同一 wheel。

```bash
(
  set -e
  for variant in A "$CANDIDATE"; do
    if [[ -f "$WORK/build/$variant-off/build.json" ]]; then continue; fi
    "$BASE_PY" -m venv --system-site-packages "$WORK/venv/$variant-off"
    bash "$SUITE/build_variant.sh" "$WORK/build/$variant-off" "$variant" off \
      "$WORK/venv/$variant-off/bin/python"
  done
)
```

构建脚本从基线创建独立源码目录，将 wheel 安装到该版本的 venv。两端 venv 都要能 `import torch, torch_npu`。诊断版将构建命令的模式及目录后缀改成 `on`，并采用相同办法安装到第二台。若留下不完整的构建目录，保留它的日志，再选一个新的绝对 `WORK` 路径重试。

另一台主机把文件分别放到自己对应的 `$WORK/build/A-off` 和 `$WORK/build/$CANDIDATE-off` 下，再执行。

```bash
(
  set -e
  for variant in A "$CANDIDATE"; do
    "$BASE_PY" -m venv --system-site-packages "$WORK/venv/$variant-off"
    "$WORK/venv/$variant-off/bin/python" -I -c 'import torch, torch_npu'
    "$WORK/venv/$variant-off/bin/python" -I -m pip install --no-deps \
      --force-reinstall "$WORK/build/$variant-off"/ascend_deepep-*.whl
  done
)
```

首次启动会由 BiSheng 编译 EP32 kernel。预留首次调用时间，保持同一版本后续块使用同一 JIT 目录。先跑正确性或单独的弃计 warm-up 块热好 JIT，记录两端 wheel、扩展、SHMEM 和 JIT hash。wheel 若重新构建，换新的 venv/build/JIT 路径或新的 `WORK`。

## 3. 准备 Golden 并跑正确性

优先复用已经验证过且 cache contract 一致的 Golden。缺失时在 CPU 上按以下命令生成，复制 `$WORK/golden` 给另一节点。两个 case 的 Golden 由 shape 分开存。BS 增加时补生成该 BS，random-balanced 和 FP8 使用各自 cache key。可双机分摊生成，分别追加 `--ranks 0-15` 和 `--ranks 16-31`。

```bash
"$WORK/venv/A-off/bin/python" -I "$SUITE/run_case.py" golden --case "$CASE" \
  --bs "$BS" --input bf16 --routing balanced --golden-dir "$WORK/golden"
```

两端执行同一条命令。脚本依次启动 A 和候选。可在 `accuracy` 前加 `--dry-run` 查看命令。若一端失败且另一端仍在等待，停止另一端，保留两端日志，修复后换新前缀。

```bash
bash "$SUITE/first_pass.sh" accuracy "$CASE" "$CANDIDATE" "$BS" "$PREFIX"
```

将 node1 的 `$WORK/runs/<run-id>/node1` 同名目录完整复制到汇总机。node0 也复制过去或在 node0 汇总。每块用如下命令验证、收齐并写入收集凭证。已将 `node0/` 和 `node1/` 放在同一个 run 根目录时，直接原地签收。

```bash
collect() {
  local block="$WORK/runs/$1"
  "$BASE_PY" "$SUITE/run_case.py" collect \
    --node0 "$block/node0" --node1 "$block/node1" --output "$block"
}

collect "$PREFIX-accuracy-a" && collect "$PREFIX-accuracy-b" && \
  (set -o pipefail; "$BASE_PY" "$SUITE/check_accuracy.py" --case "$CASE" --require-replay \
    "$WORK/runs/$PREFIX-accuracy-a" "$WORK/runs/$PREFIX-accuracy-b" --bs "$BS" 2>&1 \
    | tee "$WORK/$PREFIX-accuracy.log")
```

比较 CPU golden、32 rank BF16 原始字节、专家 counts 和累计 counts。回放在同一个 graph 中交替两套相同 shape 的输入和路由，和各自 eager 对照。出现精度差异时记录首个 rank/token/列和原始值。最终版本扩大到两个 case 的 11 个 BS。再用 `--routing random-balanced` 做混合目标回归，balanced 里同时已有纯本机和纯远端 token。需要整轮全本机或全远端时见 [诊断补点](DIAGNOSTICS.md#正确性压力用例)。

## 4. 跑第一套 ABBA

第 3 节通过后，两端执行下面的命令。脚本依次启动 A1、B1、B2、A2，每块用独立端口。重用第 3 节端口前先确认两端进程均已结束。第二、三套改用 `g2`、`g3` 前缀。改跑 R 时在两端把 `CANDIDATE` 设为 `R`，改前缀，再从构建候选及正确性开始。case4 用自己的 Golden 和前缀。

```bash
bash "$SUITE/first_pass.sh" perf "$CASE" "$CANDIDATE" "$BS" "$PREFIX" --accuracy-verified
```

收齐两端目录后运行下面的命令。

```bash
(
  set -e
  for arm in a1 b1 b2 a2; do collect "$PREFIX-perf-$arm"; done
  "$BASE_PY" "$SUITE/summarize_abba.py" --case "$CASE" --bs "$BS" --p50-max-ratio 0.98 \
    --group "$WORK/runs/$PREFIX-perf-a1" "$WORK/runs/$PREFIX-perf-b1" \
            "$WORK/runs/$PREFIX-perf-b2" "$WORK/runs/$PREFIX-perf-a2" \
    --output "$WORK/$PREFIX-abba.json"
)
```

每一轮按 32 rank 的最大 kernel Duration 取样。报告保留全部 30 轮和慢 rank，p50/p95 用第 16–30 轮。单项筛选用 p50 至少改善 2%、p95 回退至多 1% 和机制命中。最终用默认的 `--p50-max-ratio 0.50`、至少三套独立 `--group`。每组每 case/BS 比 `B1/A1` 和 `B2/A2`，取较大的比值，再跨组取中位。用同两台机器和相同 rank 映射跑完三套，期间保持开机。p50 ≤0.50、p95 ≤1.01，另附逐位结果、平台日志和机制证据。脚本输出的 `final_performance_eligible` 表示计时口径符合验收条件，每个 BS 是否达到目标读 `comparison_by_bs` 下的 `meets_thresholds`。

筛选 W 或 G 时沿用相同顺序。W 用 BS128/256，G 用 case4 BS8。相同配置下分别汇总 X、W、X+W 对 A 的结果，按任务书记录组合交互量 `T(X+W) − T(X) − T(W) + T(A)`，每个 T 用同口径 p50，保留各自配对 A 的波动。

## 5. 诊断与提交

直接调用单块启动器可以扫多个 BS、切换输入和路由，或启用 timer。在两端 Bash 定义如下函数。每块为两端选择相同的空闲端口。

```bash
run() {
  local variant=$1 mode=$2 run_id=$3 stage=$4 experiment=$5
  shift 5
  "$WORK/venv/$variant-$mode/bin/python" -I "$SUITE/run_case.py" node \
    --build "$WORK/build/$variant-$mode" --variant "$variant" --runs "$WORK/runs" \
    --jit-dir "$WORK/jit/node$NODE_RANK/$variant-$mode" \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --data-addr "$DATA_ADDR" \
    --master-port "$TORCH_PORT" --shmem-port "$SHMEM_PORT" \
    --case "$CASE" --run-id "$run_id" --stage "$stage" --experiment "$experiment" "$@"
}
```

做完整的 11 点 sweep 时，各块调用 `run` 并省略 `--bs`。正确性块追加 `--golden-dir "$WORK/golden" --check-replay`，正式计时块传入对应 `--arm`，顺序为 A1、B1、B2、A2，所有块沿用同一个实验名。单独采 clean A 可用 `run A off "$PREFIX-clean-a" perf "$CASE-${CANDIDATE,,}" --arm A1 --bs "$BS"`。

先用 A 的 timer-on build 取 BS128/256，先取 0/8/16/24，再按 timer-off ABBA 的慢 rank 补采。一个块仅保存最后一个调用的设备原始 timer，三次独立采集用三个 run ID。采完后运行 `collect`，按 [诊断补点](DIAGNOSTICS.md) 解码和留档。

```bash
CASE=case3
run A on case3-route-timer-a1 timer case3-route --bs 128 256 --timer-ranks 0,8,16,24
```

每个试验交付配对 A 与 B 的 `source.patch`、`build.json`、`case.json`、所有原始 profiler CSV、独立 timer 原始 bin、`plan.json`、逐位输出记录、两端 runtime/JIT 身份、平台日志、失败记录及 ABBA JSON。大文件可以上传到实验归档并给可取回位置和 SHA-256。若 `collect` 报非零退出、缺 CANN host plog、平台 `[ERROR]`、JIT 身份不一致或丢 rank，保留这一块供诊断并解释原因，用新 run ID 重采。日志路径与采集方式可对照昇腾文档。 [CANN 日志路径说明](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/maintenref/troubleshooting/troubleshooting_0006.html)

本地检查覆盖补丁应用、脚本语法和数据处理。现场先验证 wheel 构建、BiSheng 首次 JIT、双机建链、精度和实际收益。
