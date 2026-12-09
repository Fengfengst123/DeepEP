# panic 前后过程与结果

2026-12-08 约 23:29，MEGA32 case3 A 基线执行期间，node1 宿主 `1bca` 发生内核 NULL dereference 和 panic。崩溃线程属于本实验私有容器；直接故障在 Ascend `asdrv_esched` 事件回收队列加锁处。内存被写坏的来源尚未定位。

## 时间线

下表保留各自时间源。不同宿主、journal、日志库与 kdump 的时钟并未对齐到足以判定秒级因果关系的程度。

| 时间 | 过程/结果 | 证据 |
|---|---|---|
| 12-08 23:21:58–23:22:20 +08:00 | A 块发起，两端 worker 启动 | `evidence/raw/job/controller-events.jsonl`；[完整时间线](evidence/触发时间线.csv) |
| 启动前 gate 采样 | node0 `idle_npus=0, ready=false`；node1 `idle_npus=16, ready=true`；历史强制 barrier 放行 | 双端 `evidence/raw/job/node*/logs/perf/idle-gate.jsonl`、`npu-before.log` |
| 23:22:56.69–.70 | 两端 SHMEM init，n_pes=32，local_mem_size=54525952，timeout=600 | 两端 rank0/local-rank0 worker stdout |
| journal 23:23:47 至 23:27:51 | Hyper RoCE QP 配置失败，ret=536870913；该 boot 共 7,899 条匹配记录 | `evidence/raw/host/previous-boot-kernel.jsonl` |
| journal 23:24:18 至 23:27:31 | RCU stall；该 boot 共 14 条匹配记录 | 同上 |
| 23:27:59.560874 / .561091 | pe0/pe16 仍打印 SHMEM init success | node0/node1 local-rank0 stdout |
| 23:27:59.561770 / .562016 | 两端 `aclshmem_align(512,54525952)`；随后形成 32 个 rank 的资源记录 | worker stdout；`results/rank-records.csv` |
| 23:27:59 后 | node0 打印 `[PROFILE]`：alignment 100000×30000×20，临时空间 12,000,000,000 字节；未形成完整性能 summary | node0 worker stdout |
| node0 日志 23:29:00 左右 | AI Core/AIV/RoCE 等待错误；torch.npu.synchronize 报 507015；23:29:00.317251 开始 finalize | node0 stderr/stdout/plog |
| kdump uptime 872.754557s | PID90521 NULL dereference，访问地址0x18，驱动事件队列加锁栈 | `evidence/raw/host/kdump-original-dmesg.txt` |
| kdump uptime 874.394156s | `Kernel panic - not syncing: Fatal exception in interrupt`；vmcore DATE 约23:29:04 | 同上；`evidence/raw/vmcore/` |
| node0 日志 23:29:05.455511 | finalize 默认流同步失败，ret507015 | node0 local-rank0 stdout |
| 12-08 23:35:22 | 1bca 宿主恢复启动，新 boot ID `dbdedde4-cd0c-4ed4-9029-699f0a0983d2` | `evidence/raw/host/latest-host-metadata.txt` |
| node0 日志 23:39:08.759640 | finalize cleanup with error507015；node0最终返回1 | node0日志与exit文件 |
| 12-09 10:24:24 | observer 根据 boot ID 变化和两次空进程扫描，将 node1 原块记为 observed termination；退出码 unknown | node1 `supervisor.observed-termination.json` |
| 12-09 19:03 复核 | 1bca boot ID仍为上述恢复boot，没有更新的重启记录 | `latest-host-metadata.txt` |

7,899 和 14 是日志条数，不是独立故障次数。SHMEM 初始化成功的打印不能证明先前的底层错误已经恢复。

## 两端结果

| 项目 | node0 | node1 |
|---|---|---|
| global ranks | 0–15 | 16–31 |
| rank manifest | 16份 | 16份 |
| BS256 resources.json | 16份 | 16份 |
| 每 rank workspace | 1,256,854,016字节 | 1,256,854,016字节 |
| 每 rank symmetric buffer | 54,525,952字节 | 54,525,952字节 |
| 完整性能结果/summary | 未形成 | 未形成 |
| 原生 worker/launcher 退出码 | node0.exit=1 | 未知；宿主panic导致未wait/reap |
| supervisor.exit | 1 | `unknown`，后续observer修复记录 |
| 现象 | 507015、RoCE/core等待错误及清理失败 | 宿主NULL/panic/reboot |

逐 rank 索引与原始字段见 [results/rank-records.csv](results/rank-records.csv)、[结果JSON](results/run-outcome.json)。没有把临时资源文件或“初始化成功”冒充完整 benchmark 成功结果，也没有给这次中断运行填入延迟/精度数值。

## 内核直接故障

调用路径：

```text
drv_ascend_intf_ioctl
  → sched_fop_ioctl → sched_fop_wait_event → sched_wait_event
  → sched_thread_finish → sched_event_finish
  → sched_event_enque_lock → _raw_spin_lock_bh
  → NULL write page fault → kernel panic
```

源码和实际安装模块反汇编一致：对队列锁执行 `spin_lock_bh(&que->lock)`，锁偏移为0x18。故障时 `RBX=0`、`RDI=0x18`；vmcore事件 `0xffffc9003ce36520` 的 `event+0x10` 队列指针为0。相邻事件的队列指针仍为 `0xffffc9001a1c5d18`。这确定了“坏指针被使用”，没有确定“写坏指针的指令”。

PID90521、报RoCE错误的PID90531、容器init PID88711的cgroup均为：

```text
docker-01ea057da8e9f9027808007034115d14b90e228f9c6ee3a68b403c17e77509a3.scope
```

该名称对应本实验 node1 私有容器。证据位于 `evidence/raw/vmcore/mega32-1bca-vmcore-task-20261209.log`、`mega32-1bca-vmcore-ownership-20261209.log`、`mega32-1bca-vmcore-final-name-20261209.log`，以及 `evidence/source/` 下的驱动源码/反汇编。

| 命题 | 当前状态 |
|---|---|
| 本实验进程进入驱动路径时触发该panic | 已证实 |
| 直接故障是NULL事件队列仍被加锁 | 已证实 |
| 运行A基线即可出现这次故障，不需要V/R优化块 | 已证实 |
| Hyper RoCE失败直接写坏了该队列 | 未证实 |
| 算法越界、SHMEM参数/生命周期或退出调用导致驱动状态损坏 | 待调查 |
| A基线及SDK调用完全无bug | 未证实 |
| 换新容器或修复控制器就能根治宿主panic | 未证实 |

## 恢复与后续修复

此前已修复用户暂停记录被重试吞掉、SSH失联后对端退出、终态块重新拉起等实验控制问题，56项CPU回归通过；原设备实验继续暂停。这些修复属于实验控制，不是已验证的内核驱动修复。复现包保留事故时的代码与脚本，没有用后来的保护代码替换事故现场。

## 数据边界

完整kdump文本为2,313,825字节，SHA256：

```text
f68f103f9f45cc4704173d11380fe5907a514830f17cb3f3c1eb19162e291555
```

上一boot的kernel journal共有39,116条原始JSON记录；双端原始归档展开共286个regular files，原始tgz和采集收据也在包内。journal没有持久化最后panic行，因此最终栈以kdump为准。

vmcore是partial dump；部分CPU活跃任务指示不一致，模块缺少`sched_event`调试类型，事件字段使用已核对的机器码偏移读取。二进制vmcore未包含在本ZIP，保存位置与大小见[复现步骤](复现步骤.md)。本次只验证资料完整性，没有新增一次设备复现或确定性panic复现验证。
