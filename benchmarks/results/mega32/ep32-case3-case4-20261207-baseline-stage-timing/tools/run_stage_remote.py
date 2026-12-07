"""Launch one generic-benchmark stage on both hosts, then wait, archive and summarize it."""
import argparse
import hashlib
import json
import math
import shlex
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORKSPACE = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5",
       "-o", "ServerAliveCountMax=2", "-o", "ControlMaster=no", "-o", "ControlPath=none"]

p = argparse.ArgumentParser()
p.add_argument("--case", required=True)
p.add_argument("--mode", choices=("perf", "accuracy"), required=True)
p.add_argument("--root", type=Path, default=Path("/tmp/mega32-cases-20261207/cases"))
p.add_argument("--timeout", type=int, default=2400)
p.add_argument("--timer-post", action="store_true", help="Summarize device timers on the hosts before archiving")
a = p.parse_args()
root = a.root / a.case
meta = json.loads((root / "case-meta.json").read_text())
art = Path(meta["artifacts"])
remote_case = meta["remote_results"]


def run(command, name, timeout, **kwargs):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, **kwargs)
    (root / f"{name}.stdout").write_bytes(result.stdout)
    (root / f"{name}.stderr").write_bytes(result.stderr)
    return result


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


if a.mode == "accuracy":
    name = Path(meta["config"]).stem
    for node in (0, 1):
        state_file = f"/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207/golden-status-node{node}.txt"
        state = run(SSH + [f"ubx{node + 1}", shlex.join(["docker", "exec", f"my_megamoe_node{node}", "cat", state_file])],
                    f"node{node}-golden-status", 60).stdout.decode(errors="replace")
        assert f"{name} exit=0" in state and state.rstrip().endswith("done"), (node, name, state)

for node in (0, 1):
    run([sys.executable, str(root / "deploy.py"), "--node", str(node), "--mode", a.mode],
        f"node{node}-launch", 120).check_returncode()
print(json.dumps(dict(event="launched", case=a.case, mode=a.mode)), flush=True)


def finished(node):
    marks = [f"{remote_case}/logs/{a.mode}/finished.txt",
             f"{meta['remote_run']}/supervision/{a.mode}/supervisor.finished"]
    for mark in marks:
        command = SSH + [f"ubx{node + 1}", shlex.join(["docker", "exec", f"my_megamoe_node{node}", "test", "-f", mark])]
        try:
            if subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=30).returncode == 0:
                return True
        except subprocess.TimeoutExpired:
            pass
    return False


deadline = time.monotonic() + a.timeout
while not all(finished(node) for node in (0, 1)):
    if time.monotonic() > deadline:
        raise TimeoutError(f"{a.case} {a.mode} did not finish within {a.timeout}s")
    time.sleep(20)

if a.timer_post:
    script = Path("/tmp/mega32-cases-20261207/timer_family_summary_remote.py").read_bytes()
    for node in (0, 1):
        perf_dir, raw_dir = shlex.quote(f"{remote_case}/perf"), shlex.quote(f"{remote_case}/timer-raw")
        command = (
            "source /data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207/timer-view/venv/bin/activate && "
            f"python - {perf_dir} && mkdir -p {raw_dir} && "
            f"for f in $(find {perf_dir} -name 'rank_*_npu_time.bin'); do "
            f"mv \"$f\" {raw_dir}/$(basename $(dirname $(dirname \"$f\")))_$(basename \"$f\"); done")
        result = run(SSH + [f"ubx{node + 1}", shlex.join(["docker", "exec", "-i", f"my_megamoe_node{node}", "bash", "-c", command])],
                     f"node{node}-timer-summary", 900, input=script)
        print(json.dumps(dict(event="timer_summary", node=node, exit=result.returncode,
                              tail=result.stdout.decode(errors="replace").splitlines()[-1:],
                              error=result.stderr.decode(errors="replace")[-500:] if result.returncode else "")), flush=True)
        result.check_returncode()

for node in (0, 1):
    run([sys.executable, str(root / "collect.py"), "--node", str(node), "--mode", a.mode],
        f"node{node}-collect", 660).check_returncode()

record = dict(case=a.case, mode=a.mode, config=meta["config"], input=meta["input"], nodes=[], results={})
for node in (0, 1):
    archive = art / "archives" / f"node{node}-{a.mode}.tgz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == json.loads(archive.with_suffix(".json").read_text())["sha256"]
    errors, files = 0, {}
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if "plog" in parts:
                errors += tar.extractfile(member).read().count(b"[ERROR]")
            elif member.name.endswith((".exit", "npu-after.log", "kernel_samples.json", "accuracy.json")):
                files[member.name] = tar.extractfile(member).read()

    def text(name):
        data = files.get(f"logs/{a.mode}/{name}")
        return data.decode(errors="replace").strip() if data else None

    record["nodes"].append(dict(node=node, runner_exit=text(f"node{node}.exit"), gate_exit=text("gate.exit"),
                                platform_error_lines=errors,
                                idle_after=(text("npu-after.log") or "").count("No running processes found in NPU")))
    for name, data in files.items():
        parts = Path(name).parts
        if parts[0] != a.mode:
            continue
        rank, bs = int(parts[1].split("_")[1]), int(parts[2].split("_")[1])
        if a.mode == "perf" and name.endswith("kernel_samples.json"):
            samples = json.loads(data)
            assert len(samples) == 30, (rank, bs, len(samples))
            record["results"].setdefault(bs, {})[rank] = [s["duration_us"] for s in samples]
        elif a.mode == "accuracy" and name.endswith("accuracy.json"):
            reports = json.loads(data)
            record["results"].setdefault(bs, {})[rank] = all(item["passed"] for item in reports)
if a.mode == "perf":
    summary = {}
    for bs, ranks in sorted(record["results"].items(), key=lambda item: int(item[0])):
        assert sorted(ranks) == list(range(32)), (bs, sorted(ranks))
        rounds = [max(ranks[rank][i] for rank in range(32)) for i in range(30)]
        tail = rounds[15:]
        summary[bs] = dict(p50_us=percentile(tail, 50), p95_us=percentile(tail, 95), mean_us=statistics.mean(tail),
                           cv_pct=statistics.pstdev(tail) / statistics.mean(tail) * 100,
                           rank_mean_us=statistics.mean(statistics.mean(ranks[rank][15:]) for rank in range(32)))
    record["summary"] = summary
else:
    record["summary"] = {bs: dict(ranks_passed=sum(ranks.values()), ranks=32)
                         for bs, ranks in sorted(record["results"].items(), key=lambda item: int(item[0]))}
(art / f"{a.mode}-summary.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(case=a.case, mode=a.mode, nodes=record["nodes"], summary=record["summary"]), indent=2), flush=True)
