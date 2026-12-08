#!/usr/bin/env python3
r"""Summarize timer-off case3/case4 BF16 ABBA blocks from raw kernel_details CSV.

Example:
    python3 summarize_abba.py --case case3 --bs 1 8 \
        --group runs/A1 runs/B1 runs/B2 runs/A2 --output case3-abba.json

Repeat --group for independent ABBA sets. Omit --bs to require the full sweep.
The legacy-read capture must contain 30 serial ReduceSum/MegaMoE pairs per rank.
Use --allow-unstamped to inspect historical blocks missing a seal or launch provenance.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

ARMS = ("A1", "B1", "B2", "A2")
NODES = ("node0", "node1")
BATCH_SIZES = (1, 8, 16, 32, 48, 64, 72, 96, 128, 192, 256)
RANKS = 32
RANKS_PER_NODE = 16
ROUNDS = 30
FIRST_SELECTED_ROUND = 16
MIN_FINAL_GROUPS = 3
STAMP_NAME = "abba-block.json"
SOURCE_BASELINE = "2a8d38c1ba47dfa31740e9908367f03a80975814"
NON_PERF_NAME = re.compile(r"(?:^|[-_.])(?:timer|accuracy|stage-timing)(?:$|[-_.])", re.I)
RANK_DIR = re.compile(r"rank_(0|[1-9][0-9]*)")
BS_DIR = re.compile(r"bs_([1-9][0-9]*)")
SHA256 = re.compile(r"[a-fA-F0-9]{64}")
LAYOUTS = {
    (),
    ("perf",),
    ("node0",),
    ("node1",),
    ("node0", "perf"),
    ("node1", "perf"),
    ("perf", "node0"),
    ("perf", "node1"),
}


@dataclass(frozen=True)
class Sample:
    start: Decimal
    duration: Decimal
    kind: str
    device: str
    stream: str
    location: str


def load_stamp(root, case, arm, allow_unstamped):
    stamp = root / STAMP_NAME
    if not stamp.is_file():
        if allow_unstamped:
            return None
        raise ValueError(f"{root}: missing {STAMP_NAME}; use --allow-unstamped only for historical inspection")

    data = json.loads(stamp.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{stamp}: expected a JSON object")
    for field, expected in {
        "schema_version": 1,
        "stage": "perf",
        "case": case,
        "input": "bf16",
        "routing": "balanced",
        "arm": arm,
        "baseline": SOURCE_BASELINE,
        "platform_error_lines": [0, 0],
    }.items():
        if data.get(field) != expected:
            raise ValueError(f"{stamp}: expected {field}={expected!r}, got {data.get(field)!r}")
    if data.get("timer_enabled") is not False:
        raise ValueError(f"{stamp}: timer_enabled must be false for an ABBA performance block")
    for field in ("run_id", "experiment", "variant"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"{stamp}: {field} must be a nonempty string")
    if arm.startswith("A") != (data["variant"] == "A"):
        raise ValueError(f"{stamp}: A1/A2 require original A and B1/B2 require a candidate")
    for field in ("wheel_sha256", "config_sha256", "fixtures_sha256", "source_patch_sha256"):
        value = data.get(field)
        if not isinstance(value, str) or SHA256.fullmatch(value) is None:
            raise ValueError(f"{stamp}: {field} must be a SHA-256 hex digest")
        data[field] = value.lower()
    devices = data.get("rank_to_physical_device")
    if (
        not isinstance(devices, dict)
        or set(devices) != {str(rank) for rank in range(RANKS)}
        or any(type(device) is not int or device < 0 for device in devices.values())
        or any(
            len({devices[str(rank)] for rank in range(start, start + RANKS_PER_NODE)}) != RANKS_PER_NODE
            for start in range(0, RANKS, RANKS_PER_NODE)
        )
    ):
        raise ValueError(f"{stamp}: need 16 distinct physical devices per node for all 32 ranks")
    hosts = data.get("host_boot_ids_sha256")
    intervals = data.get("launch_intervals_monotonic_ns")
    software = data.get("software_identity")
    if not allow_unstamped and (hosts is None or intervals is None or software is None):
        raise ValueError(f"{stamp}: incomplete run provenance; use --allow-unstamped for historical inspection")
    if software is not None:
        if not isinstance(software, dict):
            raise ValueError(f"{stamp}: invalid software identity")
        shmem_sha256 = software.get("shmem_sha256")
        toolchain = software.get("toolchain")
        if (
            not isinstance(shmem_sha256, str)
            or SHA256.fullmatch(shmem_sha256) is None
            or not isinstance(toolchain, dict)
            or toolchain.get("sgid") != data.get("sgid")
            or type(toolchain.get("hns_1825_pi_on_chip")) is not int
            or toolchain["hns_1825_pi_on_chip"] not in (0, 1)
            or any(not software.get(key) for key in ("torch", "torch_npu"))
            or any(not toolchain.get(key) for key in ("cann", "catlass", "shmem_revision"))
        ):
            raise ValueError(f"{stamp}: incomplete software or SHMEM identity")
    if hosts is not None:
        if (
            not isinstance(hosts, dict)
            or set(hosts) != set(NODES)
            or any(not isinstance(value, str) or SHA256.fullmatch(value) is None for value in hosts.values())
            or len({value.lower() for value in hosts.values()}) != len(NODES)
        ):
            raise ValueError(f"{stamp}: expected two distinct host boot identity digests")
        data["host_boot_ids_sha256"] = {node: hosts[node].lower() for node in NODES}
    if intervals is not None:
        if not isinstance(intervals, dict) or set(intervals) != set(NODES):
            raise ValueError(f"{stamp}: expected both hosts' monotonic launch intervals")
        for interval in intervals.values():
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or any(type(ns) is not int or ns < 0 for ns in interval)
                or interval[0] >= interval[1]
            ):
                raise ValueError(f"{stamp}: invalid monotonic launch interval {interval!r}")
    values = data.get("bs_values")
    if (
        not isinstance(values, list)
        or not values
        or any(type(bs) is not int or bs not in BATCH_SIZES for bs in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{stamp}: bs_values must be a nonempty list of distinct campaign batch sizes")
    if type(data.get("sgid")) is not int or not 0 <= data["sgid"] <= 127:
        raise ValueError(f"{stamp}: expected a valid HNS SGID index")
    return data


def validate_stamps(stamps, batch_sizes):
    def common_value(field, blocks, context):
        values = [stamp[field] for stamp in blocks if stamp is not None and field in stamp]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"{context}: mixed {field} values {values!r}")
        return values[0] if values else None

    run_ids = [stamp["run_id"] for stamp in stamps if stamp is not None]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate run_id among ABBA arms")
    for field in (
        "experiment",
        "config_sha256",
        "routing",
        "bs_values",
        "fixtures_sha256",
        "rank_to_physical_device",
        "host_boot_ids_sha256",
        "software_identity",
        "sgid",
    ):
        value = common_value(field, stamps, "ABBA comparison")
        if field == "bs_values" and value is not None and not set(batch_sizes).issubset(value):
            raise ValueError(f"requested batch sizes {list(batch_sizes)} are not present in sealed bs_values {value}")
    A = [stamp for i, stamp in enumerate(stamps) if ARMS[i % len(ARMS)].startswith("A")]
    B = [stamp for i, stamp in enumerate(stamps) if ARMS[i % len(ARMS)].startswith("B")]
    for field in ("variant", "wheel_sha256", "source_patch_sha256"):
        left = common_value(field, A, "A1/A2 baseline arms")
        right = common_value(field, B, "B1/B2 candidate arms")
        if left is not None and left == right:
            raise ValueError(f"A and B must have distinct {field}; both report {left!r}")


def validate_phase_order(stamps):
    windows = {node: [] for node in NODES}
    complete = True
    for group_number, start in enumerate(range(0, len(stamps), len(ARMS)), start=1):
        group = stamps[start : start + len(ARMS)]
        if any(
            stamp is None
            or stamp.get("host_boot_ids_sha256") is None
            or stamp.get("launch_intervals_monotonic_ns") is None
            for stamp in group
        ):
            complete = False
            continue
        for node in NODES:
            intervals = [stamp["launch_intervals_monotonic_ns"][node] for stamp in group]
            for index, (left, right) in enumerate(zip(intervals, intervals[1:])):
                if left[1] > right[0]:
                    raise ValueError(
                        f"ABBA group {group_number}: {ARMS[index]} must finish before "
                        f"{ARMS[index + 1]} starts on {node}"
                    )
            windows[node].append((intervals[0][0], intervals[-1][1], group_number))
    group_orders = []
    for node, periods in windows.items():
        periods.sort()
        if any(left[1] > right[0] for left, right in zip(periods, periods[1:])):
            raise ValueError(f"ABBA groups overlap on {node}")
        group_orders.append([group_number for _, _, group_number in periods])
    if group_orders[0] != group_orders[1]:
        raise ValueError("ABBA groups ran in a different order on node0 and node1")
    return complete


def discover_csv(root, batch_sizes, required_layout):
    root = root.resolve()
    captures = defaultdict(list)
    seen = set()
    if not root.is_dir():
        raise ValueError(f"{root}: block directory does not exist")
    timer_roots = (root, root / "node0", root / "node1")
    if NON_PERF_NAME.search(root.name) or any((node / "timer-raw").is_dir() for node in timer_roots):
        raise ValueError(f"{root}: timer or accuracy stage supplied as a performance block")

    for path in sorted(root.rglob("kernel_details*.csv")):
        parts = path.relative_to(root).parts
        ranks = [i for i, part in enumerate(parts[:-1]) if RANK_DIR.fullmatch(part)]
        if len(ranks) != 1:
            raise ValueError(f"{path}: expected exactly one rank_<n> directory")
        rank_index = ranks[0]
        prefix = parts[:rank_index]
        if any(NON_PERF_NAME.search(part) for part in parts[:-1]):
            raise ValueError(f"{path}: timer or accuracy capture mixed with performance data")
        if prefix not in LAYOUTS or (required_layout and "perf" not in prefix):
            raise ValueError(f"{path}: expected node0/perf/rank_<n>/bs_<n> or another supported performance layout")
        if rank_index + 2 >= len(parts) or not (batch := BS_DIR.fullmatch(parts[rank_index + 1])):
            raise ValueError(f"{path}: rank directory must be followed by bs_<n>")
        rank = int(RANK_DIR.fullmatch(parts[rank_index])[1])
        bs = int(batch[1])
        if rank >= RANKS or bs not in BATCH_SIZES:
            raise ValueError(f"{path}: unexpected rank {rank} or BS {bs}")
        node = f"node{rank // RANKS_PER_NODE}"
        if any(part.startswith("node") and part != node for part in prefix):
            raise ValueError(f"{path}: global rank {rank} belongs to {node}")

        actual = path.resolve()
        if not actual.is_relative_to(root) or actual in seen:
            raise ValueError(f"{path}: duplicate profiler file or path outside its block")
        seen.add(actual)
        captures[bs, rank].append(path)

    for (bs, rank), paths in captures.items():
        if len({path.parent for path in paths}) != 1:
            raise ValueError(f"{root}: duplicate capture for BS={bs} rank={rank}")
    for bs in batch_sizes:
        missing = [rank for rank in range(RANKS) if (bs, rank) not in captures]
        if missing:
            raise ValueError(f"{root}: BS={bs} missing kernel_details CSV for ranks {missing}")
    return captures


def sample_kind(row, location):
    names = [row.get(field, "").strip().replace("_", "").lower() for field in ("Name", "Type", "Kernel Name")]
    is_mega = "megamoejit" in names
    is_reduce = any("reducesum" in name for name in names)
    if is_mega and is_reduce:
        raise ValueError(f"{location}: row names identify both ReduceSum and MegaMoE")
    if is_mega:
        return "mega"
    if is_reduce:
        return "reduce"
    return None


def read_samples(paths, rank):
    samples = []
    required = {"Start Time(us)", "Duration(us)", "Device_id", "Stream ID"}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, strict=True)
            reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
            fields = set(reader.fieldnames)
            if (
                len(fields) != len(reader.fieldnames)
                or not required <= fields
                or not fields.intersection(("Name", "Type", "Kernel Name"))
            ):
                raise ValueError(f"{path}: missing or duplicate kernel_details CSV columns")
            for row in reader:
                location = f"{path}:{reader.line_num}"
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{location}: malformed kernel_details CSV row")
                kind = sample_kind(row, location)
                if kind is None:
                    continue
                try:
                    start = Decimal(row["Start Time(us)"].strip())
                    duration = Decimal(row["Duration(us)"].strip())
                except InvalidOperation as error:
                    raise ValueError(f"{location}: invalid profiler time") from error
                if (
                    not start.is_finite()
                    or not 0 <= float(start) < math.inf
                    or not duration.is_finite()
                    or not 0 < float(duration) < math.inf
                ):
                    raise ValueError(f"{location}: expected nonnegative start and finite positive duration")
                sample = Sample(start, duration, kind, row["Device_id"].strip(), row["Stream ID"].strip(), location)
                local_rank = rank % RANKS_PER_NODE
                if sample.device != str(local_rank) or not sample.stream:
                    raise ValueError(f"{location}: expected device {local_rank} and a nonempty stream ID")
                samples.append(sample)

    samples.sort(key=lambda sample: sample.start)
    for left, right in zip(samples, samples[1:]):
        if left.start == right.start or left.start + left.duration > right.start:
            raise ValueError(f"{left.location} and {right.location}: duplicate or overlapping profiler samples")
    if [sample.kind for sample in samples] != ["reduce", "mega"] * ROUNDS:
        count = sum(sample.kind == "mega" for sample in samples)
        raise ValueError(
            f"{paths[0].parent}: expected {ROUNDS} alternating ReduceSum/MegaMoE pairs, found "
            f"{count} MegaMoE kernels in {len(samples)} measured tasks"
        )
    for kind in ("reduce", "mega"):
        if len({sample.stream for sample in samples if sample.kind == kind}) != 1:
            raise ValueError(f"{paths[0].parent}: multiple stream IDs for {kind} in one rank's capture")
    return samples[1::2]


def percentile(values, percent):
    """Linear interpolation at zero-based position (N - 1) * percent / 100."""
    values = sorted(values)
    index, fraction = divmod((len(values) - 1) * percent, 100)
    if fraction == 0:
        return values[index]
    return values[index] + (values[index + 1] - values[index]) * fraction / 100


def summarize_block(root, stamp, batch_sizes, fingerprints):
    sealed_batches = stamp.get("bs_values") if stamp is not None else None
    captures = discover_csv(root, sealed_batches or batch_sizes, required_layout=stamp is not None)
    if sealed_batches is not None and set(sealed_batches) != {bs for bs, _ in captures}:
        raise ValueError(f"{root}: the captured BS values and sealed bs_values differ")
    results = {}
    for bs in batch_sizes:
        per_rank = []
        for rank in range(RANKS):
            samples = read_samples(captures[bs, rank], rank)
            coordinates = [(str(sample.start.normalize()), str(sample.duration.normalize())) for sample in samples]
            signature = hashlib.sha256(repr(coordinates).encode("ascii")).hexdigest()
            origin = (root, bs, rank)
            if signature in fingerprints:
                raise ValueError(f"{origin}: repeated MegaMoE capture also seen at {fingerprints[signature]}")
            fingerprints[signature] = origin
            per_rank.append([sample.duration for sample in samples])

        rounds = []
        maxima = []
        for number, durations in enumerate(zip(*per_rank), start=1):
            maximum = max(durations)
            maxima.append(maximum)
            rounds.append(
                {
                    "round": number,
                    "rank_max_us": maximum,
                    "slowest_ranks": [rank for rank, duration in enumerate(durations) if duration == maximum],
                }
            )
        selected = maxima[FIRST_SELECTED_ROUND - 1 :]
        results[bs] = {"p50_us": percentile(selected, 50), "p95_us": percentile(selected, 95), "rounds": rounds}
    return {"directory": str(root), "stamp": stamp, "results": results}


def compare_groups(groups, batch_sizes, p50_limit):
    comparison = {}
    for bs in batch_sizes:
        directions = []
        for group in groups:
            results = {arm: group[arm]["results"][bs] for arm in ARMS}
            metrics = {}
            for key in ("p50_us", "p95_us"):
                forward = results["B1"][key] / results["A1"][key]
                reverse = results["B2"][key] / results["A2"][key]
                metrics[key] = {
                    "B1_over_A1": forward,
                    "B2_over_A2": reverse,
                    "worse_direction_ratio": max(forward, reverse),
                }
            metrics["p50_gap_to_target_us"] = {
                "B1_vs_A1": results["B1"]["p50_us"] - p50_limit * results["A1"]["p50_us"],
                "B2_vs_A2": results["B2"]["p50_us"] - p50_limit * results["A2"]["p50_us"],
            }
            directions.append(metrics)
        p50_ratio = statistics.median(group["p50_us"]["worse_direction_ratio"] for group in directions)
        p95_ratio = statistics.median(group["p95_us"]["worse_direction_ratio"] for group in directions)
        comparison[bs] = {
            "groups": directions,
            "median_p50_ratio": p50_ratio,
            "median_p95_ratio": p95_ratio,
            "p50_speedup": 1 / p50_ratio,
            "meets_thresholds": p50_ratio <= p50_limit and p95_ratio <= Decimal("1.01"),
        }
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("case3", "case4"), required=True)
    parser.add_argument("--profile-stage", choices=("perf",), default="perf")
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        nargs=4,
        type=Path,
        metavar=ARMS,
        help="four separately collected directories in A1 B1 B2 A2 order; repeat for more sets",
    )
    parser.add_argument("--bs", nargs="+", choices=BATCH_SIZES, type=int, default=BATCH_SIZES)
    parser.add_argument(
        "--p50-max-ratio",
        type=Decimal,
        choices=(Decimal("0.50"), Decimal("0.98")),
        default=Decimal("0.50"),
        help="0.50 for final acceptance, 0.98 for single-variant screening",
    )
    parser.add_argument(
        "--allow-unstamped",
        action="store_true",
        help="inspect historical data missing a performance seal or launch provenance",
    )
    parser.add_argument("--output", type=Path, help="write JSON to this new file; default stdout")
    args = parser.parse_args()
    if len(set(args.bs)) != len(args.bs):
        parser.error("--bs must not contain duplicates")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        roots = [root.resolve() for group in args.group for root in group]
        if len(set(roots)) != len(roots) or any(set(root.parents).intersection(roots) for root in roots):
            raise ValueError("each ABBA arm requires its own distinct, nonnested directory")
        stamps = [
            load_stamp(root, args.case, ARMS[i % len(ARMS)], args.allow_unstamped) for i, root in enumerate(roots)
        ]
        validate_stamps(stamps, args.bs)
        phase_order_attested = validate_phase_order(stamps)
        fingerprints = {}
        blocks = [summarize_block(root, stamp, args.bs, fingerprints) for root, stamp in zip(roots, stamps)]
        groups = [dict(zip(ARMS, blocks[i : i + len(ARMS)])) for i in range(0, len(blocks), len(ARMS))]
        results = compare_groups(groups, args.bs, args.p50_max_ratio)
        timer_off_stamped = all(stamp is not None for stamp in stamps)
        final_performance_eligible = (
            timer_off_stamped
            and phase_order_attested
            and all(stamp.get("software_identity") is not None for stamp in stamps)
            and len(groups) >= MIN_FINAL_GROUPS
            and args.p50_max_ratio == Decimal("0.50")
        )
        report = {
            "metric": "per-round EP32 maximum MegaMoE kernel Duration(us), local launch order",
            "case": args.case,
            "input": "bf16",
            "stage": args.profile_stage,
            "cache_flush": "legacy-read",
            "selected_rounds": [FIRST_SELECTED_ROUND, ROUNDS],
            "p50_max_ratio": args.p50_max_ratio,
            "p95_max_ratio": 1.01,
            "timer_off_attested_by_all_block_stamps": timer_off_stamped,
            "abba_order_attested_by_host_launch_intervals": phase_order_attested,
            "minimum_groups_for_final_performance_check": MIN_FINAL_GROUPS,
            "final_performance_eligible": final_performance_eligible,
            "comparison_by_bs": results,
            "groups": groups,
        }
        output = json.dumps(report, indent=2, default=float, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
        else:
            print(output, end="")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
