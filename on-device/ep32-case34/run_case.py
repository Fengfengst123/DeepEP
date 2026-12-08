#!/usr/bin/env python3
"""Build receipts, two-node launch, and collection for the EP32 case3/4 experiment."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from uuid import UUID

SUITE = Path(__file__).resolve().parent
CASES = SUITE / "cases"
BASELINE = "2a8d38c1ba47dfa31740e9908367f03a80975814"
BATCHES = (1, 8, 16, 32, 48, 64, 72, 96, 128, 192, 256)
ROUTES = ("balanced", "random-balanced", "random", "skewed")
ARMS = ("A1", "B1", "B2", "A2")
VARIANTS = ("A", "V", "R", "W", "G", "V+W", "R+W")
SHA256 = re.compile(r"[0-9a-f]{64}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def config_path(args):
    return (CASES / f"{args.case}.json").resolve(strict=True)


def bs_arg(args):
    return ",".join(map(str, args.bs))


def golden(args):
    root = args.golden_dir.resolve()
    command = [
        sys.executable,
        "-I",
        "-m",
        "deep_ep_experimental.megamoe.golden",
        "--ep-size",
        "32",
        "--config",
        str(config_path(args)),
        "--bs-values",
        bs_arg(args),
        "--ranks",
        args.ranks,
        "--routing",
        args.routing,
        "--input",
        args.input,
        "--workers",
        str(args.workers),
        "--golden-dir",
        str(root),
    ]
    return subprocess.run(command, cwd=SUITE, check=False).returncode


def build_receipt(directory, require_timer):
    recipe = read_json(directory / "build.json")
    if (
        recipe.get("baseline") != BASELINE
        or recipe.get("schema_version") != 1
        or recipe.get("variant") not in VARIANTS
        or recipe.get("timer_enabled") is not require_timer
    ):
        raise ValueError(f"{directory}: wrong source baseline, variant, or timer build")
    name = recipe["wheel"]
    if Path(name).name != name or not name.endswith(".whl"):
        raise ValueError(f"{directory}: expected a local wheel name")
    wheel = directory / name
    if sha(wheel) != recipe["wheel_sha256"]:
        raise ValueError(f"{wheel}: build.json checksum mismatch")
    return recipe, wheel


def runtime_identity(wheel, require_timer):
    import torch
    import torch_npu
    from deep_ep._native import require_native
    from deep_ep_experimental.megamoe.api import _extension

    if sys.prefix == sys.base_prefix:
        raise ValueError("Use the prepared experiment venv to launch each node")
    core, ext = require_native("EP32 on-device identity"), _extension()
    record = {
        "timer_enabled": bool(ext.timer_enabled),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
    }
    if (
        record["timer_enabled"] is not require_timer
        or ext.api_protocol != 19
        or not ext.jit_enabled
        or core.shmem_rdma_backend != "HNS_1825"
    ):
        raise ValueError("Wrong timer mode, MegaMoE extension protocol, or SHMEM backend")
    prefix = Path(sys.prefix).resolve()
    with zipfile.ZipFile(wheel) as archive:
        info = json.loads(archive.read("deep_ep/_build_info.json"))
        record["toolchain"] = {
            "cann": info["cann"],
            "catlass": info["megamoe"]["catlass"],
            "sgid": info["megamoe"].get("hns_sgid_index", 1),
            "shmem_revision": info["shmem"]["revision"],
            "hns_1825_pi_on_chip": info["shmem"]["build"]["hns_1825_pi_on_chip"],
        }
        for name, package, module in (("core", "deep_ep", core), ("extension", "deep_ep_experimental/megamoe", ext)):
            path = Path(module.__file__).resolve()
            member = f"{package}/{path.name}"
            with archive.open(member) as stream:
                expected = hashlib.file_digest(stream, "sha256").hexdigest()
            if not path.is_relative_to(prefix) or sha(path) != expected:
                raise ValueError(f"{name}: loaded {path} differs from the selected wheel {wheel}")
            record[name] = {"path": str(path), "sha256": expected}
        sdk = Path(core.shmem_library_path()).resolve()
        with archive.open("deep_ep/.libs/libshmem.so") as stream:
            expected = hashlib.file_digest(stream, "sha256").hexdigest()
        if not sdk.is_relative_to(prefix) or sha(sdk) != expected:
            raise ValueError(f"Loaded SHMEM library differs from {wheel}: {sdk}")
        record["shmem"] = {"path": str(sdk), "sha256": expected}
    return record


def npu_status(path):
    command = shutil.which("npu-smi")
    if command is None:
        raise ValueError("npu-smi is missing from the runtime environment")
    with path.open("xb") as log:
        subprocess.run([command, "info"], stdout=log, stderr=subprocess.STDOUT, timeout=60, check=True)


def check_health(path, *, require_idle=False):
    snapshot = path.read_text(encoding="utf-8", errors="replace")
    devices = re.findall(r"(?m)^\|\s*(\d+)\s*\|\s*Ascend950PR\s*\|\s*([^|]+)\|", snapshot)
    if (
        len(devices) != 16
        or len({number for number, _ in devices}) != 16
        or any(health.strip() != "OK" for _, health in devices)
    ):
        raise ValueError(f"{path}: expected 16 distinct healthy Ascend950PR devices")
    if require_idle:
        idle = set(re.findall(r"No running processes found in NPU\s+(\d+)\b", snapshot))
        if idle != {number for number, _ in devices}:
            raise ValueError(f"{path}: all 16 devices must be idle before a paired block")


def platform_logs(root):
    logs = sorted(path for path in (root / "ascend").rglob("*.log") if path.is_file() and path.stat().st_size)
    host_logs = [path for path in logs if path.name.startswith("plog") or "plog" in path.parts]
    errors = 0
    for path in logs:
        with path.open("rb") as stream:
            errors += sum(b"[ERROR]" in line for line in stream)
    return {"host_log_files": len(host_logs), "log_files": len(logs), "error_lines": errors}


def check_platform(root, summary):
    if not summary["host_log_files"]:
        raise ValueError(f"{root}: no per-run CANN host plog found under ascend/")
    if summary["error_lines"]:
        raise ValueError(f"{root}: found {summary['error_lines']} platform ERROR lines under ascend/")


def launch(command, env, log, timeout):
    with log.open("xb") as output:
        job = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, env=env, cwd=log.parent, start_new_session=True
        )
        try:
            return job.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            if job.poll() is None:
                try:
                    os.killpg(job.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    job.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(job.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    job.wait()
            return 124 if isinstance(error, subprocess.TimeoutExpired) else 130


def jit_identity(cache):
    results = {}
    for kernel in sorted(cache.glob("cache/mega_moe_ep32.*/kernel.o")):
        directory = kernel.parent
        if (directory / ".committed").is_file():
            results[directory.name] = {name: sha(directory / name) for name in ("kernel.o", "kernel.asc", "meta.json")}
    if not results:
        raise ValueError(f"{cache}: no committed EP32 JIT artifact; inspect launch.log")
    return results


def node(args):
    if sys.platform != "linux":
        raise ValueError("The node launcher requires the Linux 950PR runtime")
    if args.master_port == args.shmem_port:
        raise ValueError("Use different torchrun and SHMEM ports")
    if args.stage == "perf" and (args.arm is None or args.input != "bf16" or args.routing != "balanced"):
        raise ValueError("ABBA performance requires --arm A1/B1/B2/A2, BF16 and balanced routing")
    if args.stage != "perf" and args.arm is not None:
        raise ValueError("--arm applies to performance blocks")
    if args.stage == "accuracy" and (args.golden_dir is None or not args.golden_dir.is_dir()):
        raise ValueError("Accuracy requires --golden-dir with both nodes' CPU golden data")
    if args.check_replay and (args.stage != "accuracy" or args.input != "bf16"):
        raise ValueError("--check-replay requires BF16 accuracy")
    timer = args.stage == "timer"
    timer_ranks = []
    if timer:
        timer_ranks = [int(item) for item in args.timer_ranks.split(",")]
        if any(not 0 <= rank < 32 for rank in timer_ranks) or len(set(timer_ranks)) != len(timer_ranks):
            raise ValueError("--timer-ranks requires distinct comma-separated ranks in [0,31]")
    recipe, wheel = build_receipt(args.build.resolve(), timer)
    if args.variant is not None and recipe["variant"] != args.variant:
        raise ValueError(f"Expected variant {args.variant}, build.json contains {recipe['variant']}")
    if args.arm and args.arm.startswith("A") != (recipe["variant"] == "A"):
        raise ValueError("A1/A2 must use A and B1/B2 must use the selected candidate")
    if recipe["variant"] == "G" and args.stage == "perf" and (args.case != "case4" or 8 not in args.bs):
        raise ValueError("Use G performance on case4 with BS8 in the sweep")
    config = config_path(args)
    boot_id = UUID(Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip())
    root = args.runs.resolve() / args.run_id / f"node{args.node_rank}"
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, root / "case.json")
    records = dict(
        schema_version=1,
        stage=args.stage,
        case=args.case,
        input=args.input,
        routing=args.routing,
        bs_values=args.bs,
        run_id=args.run_id,
        experiment=args.experiment,
        node_rank=args.node_rank,
        host_boot_id_sha256=hashlib.sha256(boot_id.bytes).hexdigest(),
        config_sha256=sha(config),
        variant=recipe["variant"],
        wheel_sha256=recipe["wheel_sha256"],
        timer_enabled=timer,
        timer_ranks=timer_ranks,
        check_replay=args.check_replay,
        baseline=BASELINE,
        source_patch_sha256=recipe["patch_sha256"],
        sgid=recipe["sgid"],
    )
    if args.arm:
        records["arm"] = args.arm
    write_json(root / "node-run.json", records)

    cache = args.jit_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    cache_stamp = cache / "ep32-wheel.json"
    expected_cache = {"wheel_sha256": records["wheel_sha256"]}
    if cache_stamp.is_file():
        if read_json(cache_stamp) != expected_cache:
            raise ValueError(f"{cache}: JIT directory belongs to a different wheel")
    elif any(cache.iterdir()):
        raise ValueError(f"{cache}: choose a new JIT directory for this wheel")
    else:
        write_json(cache_stamp, expected_cache)
    asc = root / "ascend"
    asc.mkdir()
    (asc / "plog").mkdir()
    (root / "shmem").mkdir()
    env = {
        **os.environ,
        "MEGAMOE_JIT_CACHE_DIR": str(cache),
        "PYTHONNOUSERSITE": "1",
        "DEEPEP_SHMEM_ENDPOINT": f"tcp://{ipaddress.IPv4Address(args.data_addr)}:{args.shmem_port}",
        "ASCEND_WORK_PATH": str(asc),
        "ASCEND_PROCESS_LOG_PATH": str(asc / "plog"),
        "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
        "ASCEND_GLOBAL_LOG_LEVEL": "1",
        "SHMEM_LOG_PATH": str(root / "shmem"),
        "SHMEM_LOG_LEVEL": "DEBUG",
        "DEEPEP_MEGAMOE_BACKEND": "ep32",
        "DEEPEP_EP32_BLOCK_SHA256": hashlib.sha256(
            json.dumps(
                {key: value for key, value in records.items() if key not in ("node_rank", "host_boot_id_sha256")},
                sort_keys=True,
            ).encode("ascii")
        ).hexdigest(),
    }
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHON_EXEC", "ASCEND_LAUNCH_BLOCKING"):
        env.pop(name, None)
    mode = "accuracy" if args.stage == "accuracy" else "perf"
    command = [
        sys.executable,
        "-I",
        "-u",
        "-m",
        "torch.distributed.run",
        "--nnodes=2",
        "--nproc-per-node=16",
        f"--node-rank={args.node_rank}",
        f"--master-addr={args.master_addr}",
        f"--master-port={args.master_port}",
        "--max-restarts=0",
        f"--log-dir={root / 'workers'}",
        "--redirects=3",
        "--tee=3",
        str(SUITE / "bench_entry.py"),
        "--config",
        str(root / "case.json"),
        "--bs-values",
        bs_arg(args),
        "--mode",
        mode,
        "--input",
        args.input,
        "--routing",
        args.routing,
        "--output-dir",
        str(root / args.stage),
    ]
    if args.stage == "accuracy":
        command += ["--golden-dir", str(args.golden_dir.resolve())]
    if args.check_replay:
        command += ["--check-replay"]
    if timer:
        command += ["--timer", "--timer-ranks", args.timer_ranks]
    if args.case == "case4" and recipe["variant"] == "G":
        command += ["--expect-wave", "7"]

    identity = runtime_identity(wheel, timer)
    if any(recipe[key] != value for key, value in identity["toolchain"].items()):
        raise ValueError(f"{wheel}: build.json toolchain identity differs from the installed wheel")
    write_json(root / "runtime-identity.json", identity)
    (root / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    npu_status(root / "npu-before.txt")
    check_health(root / "npu-before.txt", require_idle=True)
    print(f"Running {args.stage} on node {args.node_rank}; follow {root / 'launch.log'}", flush=True)
    started = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    code = launch(command, env, root / "launch.log", args.timeout)
    finished = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    write_json(root / "exit.json", {"torchrun": code, "launch_interval_monotonic_ns": [started, finished]})
    npu_status(root / "npu-after.txt")
    platform = platform_logs(root)
    write_json(root / "platform.json", platform)
    if code != 0:
        print(f"torchrun exited {code}; inspect {root / 'launch.log'} and {root / 'workers'}", file=sys.stderr)
        return code if code > 0 else 128 - code
    check_health(root / "npu-after.txt")
    check_platform(root, platform)
    write_json(root / "jit-identity.json", jit_identity(cache))
    print(f"Completed {root}", flush=True)
    return 0


def node_metadata(directory, node_rank):
    info = read_json(directory / "node-run.json")
    if info.pop("node_rank") != node_rank:
        raise ValueError(f"{directory}: supplied as the wrong node")
    host_id = info.pop("host_boot_id_sha256", None)
    if not isinstance(host_id, str) or SHA256.fullmatch(host_id) is None:
        raise ValueError(f"{directory}: missing or invalid host boot identity digest")
    exit_record = read_json(directory / "exit.json")
    if (
        type(exit_record.get("torchrun")) is not int
        or exit_record["torchrun"] != 0
        or info["stage"] not in ("perf", "accuracy", "timer")
        or sha(directory / "case.json") != info["config_sha256"]
    ):
        raise ValueError(f"{directory}: incomplete or inconsistent run")
    interval = exit_record.get("launch_interval_monotonic_ns")
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or any(type(ns) is not int or ns < 0 for ns in interval)
        or interval[0] >= interval[1]
    ):
        raise ValueError(f"{directory}: missing or invalid monotonic launch interval")
    runtime = read_json(directory / "runtime-identity.json")
    if runtime["timer_enabled"] is not info["timer_enabled"]:
        raise ValueError(f"{directory}: runtime and build timer modes differ")
    check_health(directory / "npu-before.txt", require_idle=True)
    check_health(directory / "npu-after.txt")
    platform = platform_logs(directory)
    if read_json(directory / "platform.json") != platform:
        raise ValueError(f"{directory}: inconsistent platform log summary")
    check_platform(directory, platform)
    stage = directory / info["stage"]
    expected_ranks = set(range(16 * node_rank, 16 * (node_rank + 1)))
    ranks = {item.name for item in stage.glob("rank_*") if item.is_dir()}
    if ranks != {f"rank_{rank}" for rank in expected_ranks}:
        raise ValueError(f"{directory}: expected ranks {sorted(expected_ranks)}, found {sorted(ranks)}")
    devices, fixtures = {}, {}
    accuracy_files = ["bitwise.json", "accuracy.json"]
    if info["stage"] == "accuracy" and info["check_replay"]:
        accuracy_files.append("replay.json")
    for rank in sorted(expected_ranks):
        for bs in info["bs_values"]:
            files = stage / f"rank_{rank}" / f"bs_{bs}"
            plan = read_json(files / "plan.json")
            expected = dict(
                rank=rank,
                bs=bs,
                case=info["case"],
                input=info["input"],
                timer_enabled=info["timer_enabled"],
                max_tokens=256,
                backend="ep32",
                bf16_decode_active=False,
            )
            if any(plan.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{files}: plan metadata does not match the block")
            wave = 6 if info["case"] == "case3" else 5
            if info["variant"] == "G" and info["case"] == "case4" and info["input"] == "bf16" and bs == 8:
                wave = 7
            if (
                plan.get("effective_wave") != wave
                or plan.get("extension_path") != runtime["extension"]["path"]
                or plan.get("dispatch_qps") != 8
            ):
                raise ValueError(f"{files}: unexpected wave, runtime extension or Dispatch QPs")
            device = plan.get("physical_device")
            if type(device) is not int or device < 0 or device != devices.setdefault(str(rank), device):
                raise ValueError(f"{files}: invalid or changed physical device for rank {rank}")
            inputs = plan.get("inputs", {})
            hashes = [
                plan.get("weights_sha256"),
                *(inputs.get(key, {}).get("sha256") for key in ("activation", "topk_indices", "topk_weights")),
            ]
            if any(not isinstance(value, str) or SHA256.fullmatch(value) is None for value in hashes):
                raise ValueError(f"{files}: missing deterministic input or weight digests")
            fixtures[f"{rank}/{bs}"] = hashes
            if info["stage"] == "accuracy":
                for name in accuracy_files:
                    record = files / name
                    if not record.is_file() or record.stat().st_size == 0:
                        raise ValueError(f"{record}: missing or empty accuracy record")
            elif not any(files.rglob("kernel_details*.csv")):
                raise ValueError(f"{files}: missing raw profiler export")
        if info["stage"] == "timer" and rank in info["timer_ranks"]:
            for bs in info["bs_values"]:
                raw = stage / f"bs_{bs}" / "timer" / f"rank_{rank}_npu_time.bin"
                if not raw.is_file() or raw.stat().st_size == 0:
                    raise ValueError(f"{raw}: missing raw diagnostic timer buffer")
    if len(set(devices.values())) != 16:
        raise ValueError(f"{directory}: local ranks do not map to 16 distinct physical devices")
    return info, runtime, read_json(directory / "jit-identity.json"), devices, fixtures, host_id, interval


def collect(args):
    nodes = (args.node0.resolve(strict=True), args.node1.resolve(strict=True))
    output = args.output.resolve()
    info, runtime, jit, devices, fixtures, host_id, interval = node_metadata(nodes[0], 0)
    other, other_runtime, other_jit, other_devices, other_fixtures, other_host_id, other_interval = node_metadata(nodes[1], 1)
    if info != other:
        raise ValueError("Node run recipes differ; compare node-run.json")
    if host_id == other_host_id:
        raise ValueError("Both node receipts have the same host boot identity")
    for key in ("core", "extension", "shmem"):
        if runtime[key]["sha256"] != other_runtime[key]["sha256"]:
            raise ValueError(f"Nodes loaded different {key} binaries")
    if any(runtime[key] != other_runtime[key] for key in ("torch", "torch_npu")):
        raise ValueError("Torch or torch_npu versions differ between nodes")
    toolchain = runtime["toolchain"]
    if toolchain != other_runtime["toolchain"] or toolchain["sgid"] != info["sgid"]:
        raise ValueError("CANN, SHMEM, CATLASS or SGID identities differ")
    if not jit or {k: v["kernel.asc"] for k, v in jit.items()} != {k: v["kernel.asc"] for k, v in other_jit.items()}:
        raise ValueError("EP32 JIT keys or generated sources differ between nodes")
    if {k: v["kernel.o"] for k, v in jit.items()} != {k: v["kernel.o"] for k, v in other_jit.items()}:
        raise ValueError("EP32 kernel.o hashes differ across nodes; compare CANN/BiSheng and JIT receipts")

    copy_nodes = not (nodes[0] == output / "node0" and nodes[1] == output / "node1")
    if copy_nodes:
        if any(output.is_relative_to(directory) for directory in nodes):
            raise ValueError("Use a separate collection directory")
        output.mkdir(parents=True, exist_ok=False)
        for node_rank, directory in enumerate(nodes):
            shutil.copytree(directory, output / f"node{node_rank}")
    seal = {"perf": "abba-block.json", "accuracy": "accuracy-block.json", "timer": "timer-block.json"}[info["stage"]]
    info.update(
        platform_error_lines=[0, 0],
        software_identity={
            "torch": runtime["torch"],
            "torch_npu": runtime["torch_npu"],
            "shmem_sha256": runtime["shmem"]["sha256"],
            "toolchain": toolchain,
        },
        rank_to_physical_device=devices | other_devices,
        host_boot_ids_sha256={"node0": host_id, "node1": other_host_id},
        launch_intervals_monotonic_ns={"node0": interval, "node1": other_interval},
        fixtures_sha256=hashlib.sha256(
            json.dumps(fixtures | other_fixtures, sort_keys=True).encode("ascii")
        ).hexdigest(),
    )
    target = output / seal
    try:
        write_json(target, info)
    except FileExistsError:
        if read_json(target) != info:
            raise ValueError(f"{target}: existing collection receipt differs")
    print(f"Collected {output / seal}")
    return 0


def safe_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,99}", value):
        raise argparse.ArgumentTypeError("Use a simple run or experiment name")
    return value


def port(value):
    result = int(value)
    if not 1024 <= result <= 65535:
        raise argparse.ArgumentTypeError("Expected a port in [1024,65535]")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--case", choices=("case3", "case4"), required=True)
    common.add_argument("--bs", nargs="+", choices=BATCHES, type=int, default=list(BATCHES))
    common.add_argument("--input", choices=("bf16", "fp8"), default="bf16")
    common.add_argument("--routing", choices=ROUTES, default="balanced")

    prep = sub.add_parser("golden", parents=[common], help="Generate CPU golden for this case and routing")
    prep.set_defaults(handler=golden)
    prep.add_argument("--golden-dir", type=Path, required=True)
    prep.add_argument("--ranks", default="0-31")
    prep.add_argument("--workers", type=int, default=4)

    launch_node = sub.add_parser("node", parents=[common], help="Launch one half of the same two-node block")
    launch_node.set_defaults(handler=node)
    launch_node.add_argument("--build", type=Path, required=True, help="Directory containing build.json and the wheel")
    launch_node.add_argument("--variant", choices=VARIANTS, help="Expected variant in build.json")
    launch_node.add_argument("--runs", type=Path, required=True)
    launch_node.add_argument("--run-id", type=safe_name, required=True)
    launch_node.add_argument("--experiment", type=safe_name, required=True)
    launch_node.add_argument("--stage", choices=("perf", "accuracy", "timer"), required=True)
    launch_node.add_argument("--arm", choices=ARMS)
    launch_node.add_argument("--node-rank", type=int, choices=(0, 1), required=True)
    launch_node.add_argument("--master-addr", required=True)
    launch_node.add_argument("--data-addr", required=True)
    launch_node.add_argument("--master-port", type=port, required=True)
    launch_node.add_argument("--shmem-port", type=port, required=True)
    launch_node.add_argument("--jit-dir", type=Path, required=True, help="Node-local DeepJIT cache for this build")
    launch_node.add_argument("--golden-dir", type=Path)
    launch_node.add_argument("--timer-ranks", default="0,8,16,24")
    launch_node.add_argument("--timeout", type=int, default=2400)
    launch_node.add_argument("--check-replay", action="store_true")

    gather = sub.add_parser("collect", help="Verify and seal a completed node0/node1 pair")
    gather.set_defaults(handler=collect)
    gather.add_argument("--node0", type=Path, required=True)
    gather.add_argument("--node1", type=Path, required=True)
    gather.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    try:
        if hasattr(args, "bs") and len(set(args.bs)) != len(args.bs):
            raise ValueError("--bs entries must be unique")
        if getattr(args, "timeout", 1) < 1 or getattr(args, "workers", 1) < 1:
            raise ValueError("Timeout and workers must be positive")
        return args.handler(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
