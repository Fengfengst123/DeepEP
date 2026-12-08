#!/usr/bin/env python3
"""Check original CPU golden results and bytewise A/B accuracy across all EP32 ranks."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

CASES = {"case3": (3840, 12), "case4": (4096, 20)}
BATCH_SIZES = (1, 8, 16, 32, 48, 64, 72, 96, 128, 192, 256)
RANKS = 32
RANK_DIR = re.compile(r"rank_(0|[1-9][0-9]*)")
BS_DIR = re.compile(r"bs_([1-9][0-9]*)")
SHA256 = re.compile(r"[0-9a-f]{64}", re.I)
OTHER_STAGE = re.compile(r"(?:^|[-_.])(?:perf|timer|stage-timing)(?:$|[-_.])", re.I)
LAYOUTS = {
    (),
    ("accuracy",),
    ("node0",),
    ("node1",),
    ("node0", "accuracy"),
    ("node1", "accuracy"),
    ("accuracy", "node0"),
    ("accuracy", "node1"),
}
WIDTH = {"bf16le": 2, "i32le": 4, "i64le": 8, "f32le": 4}
REPLAY_PATTERN = (0, 1, 0, 1)


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def require_fields(value, expected, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a JSON object")
    for field, target in expected.items():
        item = value.get(field)
        if type(item) is not type(target) or item != target:
            raise ValueError(f"{where}: expected {field}={target!r}, got {item!r}")


def validate_sha(value, where):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{where}: expected a SHA-256 hex digest")
    return value.lower()


def validate_stamp(root, args):
    paths = [root / name for name in ("accuracy-block.json", "abba-block.json") if (root / name).is_file()]
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError(f"{root}: multiple block provenance files")
    path = paths[0]
    data = read_object(path)
    require_fields(data, dict(stage="accuracy", case=args.case, input=args.input, timer_enabled=False), path)
    if "routing" in data:
        require_fields(data, {"routing": args.routing}, path)
    if "check_replay" in data and type(data["check_replay"]) is not bool:
        raise ValueError(f"{path}: check_replay must be a boolean")
    if "platform_error_lines" in data:
        require_fields(data, {"platform_error_lines": [0, 0]}, path)
    for field in ("experiment", "run_id", "variant"):
        if field in data and (not isinstance(data[field], str) or not data[field].strip()):
            raise ValueError(f"{path}: expected nonempty {field}")
    for field in ("wheel_sha256", "config_sha256"):
        if field in data:
            data[field] = validate_sha(data[field], f"{path}/{field}")
    if "host_boot_ids_sha256" in data:
        hosts = data["host_boot_ids_sha256"]
        if not isinstance(hosts, dict) or set(hosts) != {"node0", "node1"}:
            raise ValueError(f"{path}: expected both hosts' boot identity digests")
        hosts = {node: validate_sha(value, f"{path}/{node}") for node, value in hosts.items()}
        if hosts["node0"] == hosts["node1"]:
            raise ValueError(f"{path}: both nodes have the same host boot identity")
        data["host_boot_ids_sha256"] = hosts
    if "bs_values" in data:
        values = data["bs_values"]
        if (
            not isinstance(values, list)
            or not values
            or any(type(bs) is not int or bs not in BATCH_SIZES for bs in values)
            or len(set(values)) != len(values)
            or not set(args.bs).issubset(values)
        ):
            raise ValueError(f"{path}: requested batch sizes are outside a valid sealed bs_values list")
    return data


def compare_stamps(left, right):
    if (left is None) != (right is None):
        raise ValueError("A/B provenance differs: one block is sealed and the other has no block seal")
    if left is None:
        return
    for field in (
        "experiment",
        "config_sha256",
        "bs_values",
        "routing",
        "fixtures_sha256",
        "rank_to_physical_device",
        "host_boot_ids_sha256",
        "software_identity",
        "check_replay",
    ):
        if left.get(field) != right.get(field):
            raise ValueError(f"A/B seals disagree on {field}")
    if left.get("run_id") is not None and left["run_id"] == right.get("run_id"):
        raise ValueError("A/B seals have the same run_id")
    for field in ("variant", "wheel_sha256"):
        if left.get(field) is not None and left[field] == right.get(field):
            raise ValueError(f"A/B seals have the same {field}")


def discover(root, requested):
    captures = {}
    seen = set()
    if not root.is_dir() or OTHER_STAGE.search(root.name):
        raise ValueError(f"{root}: expected an accuracy run directory")
    for record in sorted(root.rglob("bitwise.json")):
        part = record.relative_to(root).parts
        if len(part) < 3 or part[:-3] not in LAYOUTS:
            raise ValueError(f"{record}: unexpected accuracy layout or mixed stage")
        rank_match, bs_match = RANK_DIR.fullmatch(part[-3]), BS_DIR.fullmatch(part[-2])
        if not rank_match or not bs_match:
            raise ValueError(f"{record}: expected rank_<n>/bs_<n>/bitwise.json")
        rank, bs = int(rank_match[1]), int(bs_match[1])
        if not 0 <= rank < RANKS or bs not in BATCH_SIZES:
            raise ValueError(f"{record}: unexpected rank {rank} or BS {bs}")
        if any(node.startswith("node") and node != f"node{rank // 16}" for node in part[:-3]):
            raise ValueError(f"{record}: global rank {rank} is on the wrong node")
        resolved = record.resolve()
        if not resolved.is_relative_to(root) or resolved in seen or (bs, rank) in captures:
            raise ValueError(f"{record}: duplicate accuracy record or path outside this block")
        seen.add(resolved)
        captures[bs, rank] = record

    for bs in requested:
        missing = [rank for rank in range(RANKS) if (bs, rank) not in captures]
        if missing:
            raise ValueError(f"{root}: BS={bs} missing accuracy records for ranks {missing}")
    return captures


def verify_golden(path, bs):
    reports = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(reports, list) or len(reports) != RANKS:
        raise ValueError(f"{path}: expected all 32 packaged CPU golden reports")
    ranks = set()
    for report in reports:
        require_fields(
            report,
            dict(
                passed=True,
                finite=True,
                counts_equal=True,
                cumulative_counts_equal=True,
                policy="cpu_mixed_error",
                check_tokens=0,
                checked_token_count=bs,
                total_tokens=bs,
            ),
            path,
        )
        rank = report.get("rank")
        if type(rank) is not int or not 0 <= rank < RANKS or rank in ranks:
            raise ValueError(f"{path}: duplicate or invalid CPU golden rank {rank!r}")
        ranks.add(rank)


def tensor_metadata(record, dtype, shape, where):
    size = math.prod(shape) * WIDTH[dtype]
    require_fields(record, dict(dtype=dtype, shape=list(shape), bytes=size), where)
    return validate_sha(record.get("sha256"), where)


def verify_payload(directory, data, name, dtype, shape):
    file = f"{name}.{dtype}"
    where = directory / file
    metadata = data.get(name)
    checksum = tensor_metadata(metadata, dtype, shape, where)
    require_fields(metadata, {"file": file}, where)
    if where.is_symlink() or where.stat().st_size != metadata["bytes"]:
        raise ValueError(f"{where}: payload location or byte length does not match the record")
    payload = where.read_bytes()
    if len(payload) != metadata["bytes"] or hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"{where}: payload byte length or SHA-256 does not match the record")
    return payload


def verify_replay(path, rank, bs, data):
    report = read_object(path)
    require_fields(report, dict(schema_version=1, rank=rank, bs=bs, passed=True, all_ranks_passed=True), path)
    eager, replays = report.get("eager"), report.get("replays")
    if (
        not isinstance(eager, list)
        or len(eager) != 2
        or not isinstance(replays, list)
        or len(replays) != len(REPLAY_PATTERN)
    ):
        raise ValueError(f"{path}: expected two eager patterns and four ACLGraph replay rounds")

    def checksums(row):
        require_fields(row, {"finite": True}, path)
        return tuple(validate_sha(row.get(f"{name}_sha256"), path) for name in ("output", "counts"))

    outcomes = [checksums(row) for row in eager]
    original = tuple(data[name]["sha256"].lower() for name in ("output", "counts"))
    if outcomes[0] != original or outcomes[0][0] == outcomes[1][0]:
        raise ValueError(f"{path}: eager patterns do not match accuracy bytes or did not change output")
    for pattern, row in zip(REPLAY_PATTERN, replays):
        require_fields(row, dict(pattern=pattern, matches_eager=True), path)
        if checksums(row) != outcomes[pattern]:
            raise ValueError(f"{path}: replay digest differs from eager pattern {pattern}")
    return outcomes


def read_accuracy(path, args, bs, rank):
    data = read_object(path)
    require_fields(
        data,
        dict(
            schema_version=1,
            case=args.case,
            input=args.input,
            routing=args.routing,
            rank=rank,
            bs=bs,
            cpu_golden_passed=True,
            check_tokens=0,
        ),
        path,
    )
    directory = path.parent
    verify_golden(directory / "accuracy.json", bs)
    plan_path = directory / "plan.json"
    require_fields(
        read_object(plan_path),
        dict(
            schema_version=1,
            case=args.case,
            input=args.input,
            rank=rank,
            bs=bs,
            backend="ep32",
            timer_enabled=False,
            bf16_decode_active=False,
            max_tokens=256,
        ),
        plan_path,
    )
    hidden, experts = CASES[args.case]
    inputs = data.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(f"{path}: missing benchmark input digests")
    input_specs = {
        "activation": ("bf16le", (bs, hidden)),
        "topk_indices": ("i64le", (bs, 8)),
        "topk_weights": ("f32le", (bs, 8)),
    }
    input_hashes = {
        name: tensor_metadata(inputs.get(name), dtype, shape, f"{path}/inputs/{name}")
        for name, (dtype, shape) in input_specs.items()
    }
    payloads = {
        name: verify_payload(directory, data, name, dtype, shape)
        for name, dtype, shape in (
            ("output", "bf16le", (bs, hidden)),
            ("counts", "i32le", (experts,)),
            ("cumulative_counts", "i32le", (experts,)),
        )
    }
    replay = verify_replay(directory / "replay.json", rank, bs, data) if args.require_replay else None
    return input_hashes, payloads, replay


def compare_payload(name, left, right, hidden, context):
    if left == right:
        return
    offset = next(i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1])
    width = WIDTH["bf16le" if name == "output" else "i32le"]
    index = offset // width
    start = index * width
    a = int.from_bytes(left[start : start + width], "little")
    b = int.from_bytes(right[start : start + width], "little")
    if name == "output":
        token, column = divmod(index, hidden)
        location = f"token={token} column={column}"
    else:
        location = f"local_expert={index}"
    raise ValueError(
        f"{context}: {name} mismatch at {location} (zero-based), "
        f"little-endian raw A=0x{a:0{width * 2}x} B=0x{b:0{width * 2}x}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--bs", nargs="+", type=int, metavar="N", default=BATCH_SIZES)
    parser.add_argument("--input", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--routing", choices=("balanced", "random-balanced", "random", "skewed"), default="balanced")
    parser.add_argument(
        "--require-replay", action="store_true", help="validate and compare four BF16 graph replay rounds"
    )
    parser.add_argument("runs", nargs=2, metavar=("A_RUN", "B_RUN"), type=Path)
    # Move trailing run paths before --bs so its variable-length list ends at the last batch size.
    argv = sys.argv[1:]
    if (
        "--bs" in argv
        and len(argv) >= 2
        and all(not part.startswith("-") and not part.isdecimal() for part in argv[-2:])
    ):
        argv = argv[-2:] + argv[:-2]
    args = parser.parse_args(argv)
    if len(set(args.bs)) != len(args.bs) or any(bs not in BATCH_SIZES for bs in args.bs):
        parser.error("--bs must contain distinct values from the 11 case3/case4 batch sizes")
    if args.require_replay and args.input != "bf16":
        parser.error("--require-replay needs --input bf16")
    left, right = (path.resolve() for path in args.runs)
    if left == right or left in right.parents or right in left.parents:
        parser.error("A and B must use distinct, nonnested accuracy run directories")
    try:
        seals = [validate_stamp(block, args) for block in (left, right)]
        compare_stamps(*seals)
        sealed_replay = seals[0].get("check_replay") if seals[0] is not None else None
        if args.require_replay and sealed_replay is False:
            raise ValueError("A/B blocks were sealed without ACLGraph replay")
        args.require_replay = args.require_replay or sealed_replay is True
        if args.require_replay and args.input != "bf16":
            raise ValueError("ACLGraph replay needs BF16 accuracy")
        found = [
            discover(block, seal.get("bs_values", args.bs) if seal else args.bs)
            for block, seal in zip((left, right), seals)
        ]
        for block, seal, captures in zip((left, right), seals, found):
            if seal is not None and "bs_values" in seal and set(seal["bs_values"]) != {bs for bs, _ in captures}:
                raise ValueError(f"{block}: captured batch sizes differ from the declared bs_values")
        for bs in args.bs:
            for rank in range(RANKS):
                a, b = [read_accuracy(captures[bs, rank], args, bs, rank) for captures in found]
                context = f"{args.case} BS={bs} rank={rank}"
                for name, digest in a[0].items():
                    if digest != b[0][name]:
                        raise ValueError(f"{context}: benchmark input digest differs for {name}")
                for name, payload in a[1].items():
                    compare_payload(name, payload, b[1][name], CASES[args.case][0], context)
                if a[2] != b[2]:
                    raise ValueError(f"{context}: cross-block eager/replay digest mismatch")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    suffix = " with ACLGraph replay equality" if args.require_replay else ""
    print(
        f"{args.case} {args.input} {args.routing}: CPU golden and bytewise equality passed "
        f"for 32 ranks at BS={','.join(map(str, args.bs))}{suffix}"
    )


if __name__ == "__main__":
    main()
