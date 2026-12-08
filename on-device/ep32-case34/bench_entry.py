#!/usr/bin/env python3
"""Run the installed case3/case4 EP32 benchmark with audited capture and accuracy artifacts."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

FLUSH_BYTES = 256 * 1024**2
MAX_TOKENS = 256
MODEL_FIELDS = ("hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts")
CASES = {(3840, 1280, 384, 8, 0): "case3", (4096, 1536, 640, 8, 0): "case4"}


def precise_samples(directory, iterations, *, require_read_sum=False):
    """Validate the archived legacy-read sequence with unrounded local timestamps."""
    sequence = []
    for path in sorted(Path(directory).rglob("kernel_details*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for number, raw in enumerate(csv.DictReader(stream), start=2):
                row = {key.strip(): (value or "").strip() for key, value in raw.items() if key is not None}
                name = " ".join(row.get(key, "") for key in ("Name", "Type", "Kernel Name"))
                normalized = name.replace("_", "").lower()
                kind = "mega" if "megamoe" in normalized else "reduce" if "reducesum" in normalized else None
                if kind is None or (kind == "reduce" and not require_read_sum):
                    continue
                try:
                    start = Decimal(row["Start Time(us)"])
                    duration = Decimal(row["Duration(us)"])
                except (KeyError, InvalidOperation) as error:
                    raise ValueError(f"{path}:{number}: invalid profiler timing") from error
                if (
                    not start.is_finite()
                    or start < 0
                    or not math.isfinite(float(start))
                    or not duration.is_finite()
                    or not 0 < float(duration) < math.inf
                ):
                    raise ValueError(f"{path}:{number}: invalid profiler start or duration")
                sample = dict(
                    start_us=float(start),
                    start_us_decimal=str(start),
                    duration_us=float(duration),
                    device_id=row.get("Device_id"),
                    stream_id=row.get("Stream ID"),
                    name=name,
                    file=str(path),
                    row=number,
                )
                sequence.append((start, start + duration, kind, sample))
    sequence.sort(key=lambda item: item[0])
    expected = ["reduce", "mega"] * iterations if require_read_sum else ["mega"] * iterations
    kinds = set(expected)
    if (
        [item[2] for item in sequence] != expected
        or len({item[3]["device_id"] for item in sequence}) != 1
        or any(not item[3]["device_id"] or not item[3]["stream_id"] for item in sequence)
        or any(len({item[3]["stream_id"] for item in sequence if item[2] == kind}) != 1 for kind in kinds)
        or any(left[1] > right[0] or left[0] == right[0] for left, right in zip(sequence, sequence[1:]))
    ):
        raise ValueError(
            f"{directory}: invalid capture, expected {iterations} serial MegaMoE"
            f"{' / ReduceSum pairs' if require_read_sum else ' kernels'} on one device"
        )
    return [item[3] for item in sequence if item[2] == "mega"]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def tensor_bytes(torch, tensor, dtype):
    value = tensor.detach().cpu().contiguous()
    if dtype == "bf16le" and value.dtype == torch.bfloat16:
        array = value.view(torch.int16).numpy().astype("<i2", copy=False)
    elif dtype == "i32le" and value.dtype == torch.int32:
        array = value.numpy().astype("<i4", copy=False)
    else:
        raise ValueError(f"Expected {dtype}, got {value.dtype}")
    return array.tobytes(order="C")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def save_tensor(directory, name, tensor, dtype, torch):
    payload = tensor_bytes(torch, tensor, dtype)
    path = directory / f"{name}.{dtype}"
    with path.open("xb") as stream:
        stream.write(payload)
    return dict(file=path.name, dtype=dtype, shape=list(tensor.shape), bytes=len(payload), sha256=digest(payload))


def input_digests(activation, ids, weights):
    # The benchmark generator returns BF16-rounded values stored as FP32.
    # Recover their original BF16 codes without another numerical conversion.
    codes = (activation.view("uint32") >> 16).astype("<u2", copy=False)
    return {
        key: dict(dtype=dtype, shape=list(array.shape), bytes=array.nbytes, sha256=digest(array.tobytes(order="C")))
        for key, dtype, array in (
            ("activation", "bf16le", codes),
            ("topk_indices", "i64le", ids.astype("<i8", copy=False)),
            ("topk_weights", "f32le", weights.astype("<f4", copy=False)),
        )
    }


def check_replay(torch, forward, group, y, l1, l2, buffer, options, accuracy_record):
    """Capture one public forward and compare two same-shape input patterns to eager."""
    stream = buffer._runtime.stream
    x = options["x"]
    bs = y.shape[0]
    routes = buffer.topk_idx[:bs]
    stats = torch.empty_like(options["cumulative_local_expert_recv_stats"])
    call = dict(options, cumulative_local_expert_recv_stats=stats, timer=None)

    def outcome():
        stream.synchronize()
        return dict(
            output_sha256=digest(tensor_bytes(torch, y, "bf16le")),
            counts_sha256=digest(tensor_bytes(torch, stats, "i32le")),
            finite=bool(torch.isfinite(y).all().item()),
        )

    def execute(pattern, graph=None):
        x.copy_(original_x if pattern == 0 else changed_x)
        routes.copy_(original_routes if pattern == 0 else changed_routes)
        y.fill_(float("nan"))
        stats.zero_()
        mode = "graph" if graph is not None else "eager"
        group.barrier(f"EP32 replay {mode} BS={bs} pattern={pattern}")
        if graph is not None:
            graph.replay()
        else:
            forward(y, l1, l2, buffer, **call)
        return outcome()

    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        original_x = x.clone()
        original_routes = routes.clone()
        original_y = y.clone()
        changed_x = -original_x
        changed_routes = (original_routes + 1) % buffer.num_experts
        try:
            eager = [execute(pattern) for pattern in (0, 1)]
            stream.synchronize()
            group.barrier(f"EP32 graph capture BS={bs}")
            with torch.npu.graph(graph, stream=stream):
                forward(y, l1, l2, buffer, **call)
            patterns = (0, 1, 0, 1)
            rounds = []
            for pattern in patterns:
                result = execute(pattern, graph)
                rounds.append(dict(pattern=pattern, matches_eager=result == eager[pattern], **result))
        finally:
            stream.synchronize()
            x.copy_(original_x)
            routes.copy_(original_routes)
            y.copy_(original_y)
            stream.synchronize()
    del graph
    first = eager[0]
    passed = (
        first["output_sha256"] == accuracy_record["output"]["sha256"]
        and first["counts_sha256"] == accuracy_record["counts"]["sha256"]
        and all(item["finite"] for item in eager)
        and first["output_sha256"] != eager[1]["output_sha256"]
        and all(row["matches_eager"] for row in rounds)
    )
    all_passed = group.all_gather(passed, f"EP32 graph comparison BS={bs}")
    return dict(
        schema_version=1,
        rank=group.rank(),
        bs=bs,
        eager=eager,
        replays=rounds,
        passed=passed,
        all_ranks_passed=all(all_passed),
    )


class Campaign:
    def __init__(self, args, config, group, options, torch, api):
        self.args, self.group, self.options, self.torch = args, group, options, torch
        self.config = config
        self.case = CASES.get(tuple(config["model"][field] for field in MODEL_FIELDS))
        self.rank = group.rank()
        self.recorded = set()
        self.input_records = {}
        self.weights_sha256 = None
        self.last_accuracy_call = None
        self.original_forward = api.fp8_fp4_mega_moe
        if self.case is None or group.size() != 32 or int(os.environ["LOCAL_WORLD_SIZE"]) != 16:
            raise ValueError("Expected case3/case4 on two 16-rank hosts")
        if len(set(config["bs_values"])) != len(config["bs_values"]) or any(
            bs > MAX_TOKENS for bs in config["bs_values"]
        ):
            raise ValueError("EP32 campaign needs distinct active BS values in [1,256]")
        if args.mode == "perf" and (config["warmup"], config["iters"]) != (20, 30):
            raise ValueError("EP32 legacy-read performance requires 20 warmups and 30 profiler rounds")
        if options.expect_wave == 7 and self.case != "case4":
            raise ValueError("--expect-wave 7 is only supported for case4")
        if options.check_replay and (args.mode != "accuracy" or args.input != "bf16" or args.timer):
            raise ValueError("--check-replay requires BF16 accuracy without --timer")
        self.extension = api._extension()
        if bool(self.extension.timer_enabled) != args.timer:
            raise ValueError(f"Wheel timer_enabled={self.extension.timer_enabled}; expected {args.timer}")
        self.default_wave = 6 if self.case == "case3" else 5
        from deep_ep._machine import physical_device

        self.physical_device = physical_device()

    def directory(self, bs):
        return self.args.output_dir / f"rank_{self.rank}" / f"bs_{bs}"

    def forward(self, y, l1, l2, buffer, **kwargs):
        bs = y.shape[0]
        first = bs not in self.recorded
        if first:
            if buffer._backend_name != "ep32" or buffer._plan is None:
                raise ValueError(f"Expected prepared EP32 plan, got {buffer._backend_name}")
            if buffer.num_max_tokens_per_rank != MAX_TOKENS:
                raise ValueError(f"Expected EP32 arena capacity {MAX_TOKENS}, got {buffer.num_max_tokens_per_rank}")
            if (kwargs.get("x") is not None) != (self.args.input == "bf16"):
                raise ValueError(f"Public forward input mode differs from --input {self.args.input}")
        result = self.original_forward(y, l1, l2, buffer, **kwargs)
        if first:
            plan = buffer._plan
            wave = plan.effective_wave
            expected = self.default_wave
            if self.case == "case4" and self.args.input == "bf16" and bs == 8:
                expected = self.options.expect_wave or 5
            from deep_ep_experimental.megamoe.benchmark import inputs

            self.input_records[bs] = input_digests(
                *inputs(self.config, self.rank, bs, self.args.routing, world=self.group.size())
            )
            info = dict(
                schema_version=1,
                case=self.case,
                rank=self.rank,
                bs=bs,
                input=self.args.input,
                backend=buffer._backend_name,
                effective_wave=wave,
                expected_wave=expected,
                bf16_decode_active=bool(plan.bf16_decode_active),
                max_tokens=buffer.num_max_tokens_per_rank,
                workspace_bytes=plan.workspace_bytes,
                timer_enabled=bool(self.extension.timer_enabled),
                extension_path=str(Path(self.extension.__file__).resolve()),
                api_protocol=self.extension.api_protocol,
                combine_reduce_version=self.extension.combine_reduce_version,
                dispatch_qps=self.extension.dispatch_qps,
                configured_combine_qps=self.extension.combine_qps,
                physical_device=self.physical_device,
                inputs=self.input_records[bs],
                weights_sha256=self.weights_sha256,
            )
            write_json(self.directory(bs) / "plan.json", info)
            if wave != expected or info["bf16_decode_active"]:
                raise ValueError(f"Unexpected EP32 case3/case4 plan: {info}")
            self.recorded.add(bs)
        if self.options.check_replay and kwargs.get("cumulative_local_expert_recv_stats") is not None:
            self.last_accuracy_call = (y, l1, l2, buffer, kwargs)
        return result


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--expect-wave",
        type=int,
        choices=(5, 7),
        help="Expected case4 BF16 BS8 effective wave when present (default: 5)",
    )
    parser.add_argument(
        "--check-replay",
        action="store_true",
        help="In BF16 accuracy, capture one forward and verify repeated ACLGraph replay",
    )
    options, remaining = parser.parse_known_args()
    if "-h" in remaining or "--help" in remaining:
        print("EP32 bench_entry.py options:")
        parser.print_help()

    import torch
    from deep_ep_experimental.megamoe import api, backend, benchmark, performance, reference

    original_collect = benchmark.collect_profile
    original_accuracy = benchmark.accuracy
    original_run = benchmark.run
    original_select = backend.select_backend
    original_buffer = api.SymmBuffer
    original_make_weights = reference.make_weights
    flush = None
    sum_out = None

    def ep32_backend(*args, **kwargs):
        name = original_select(*args, **kwargs)
        if name != "ep32":
            raise RuntimeError(f"Expected the EP32 MTE+RoCE backend, got {name}")
        return name

    def flushed_collect(call, group, torch_module, config, prefix, directory, bs, **kwargs):
        nonlocal flush, sum_out
        if flush is None:
            flush = torch.zeros((FLUSH_BYTES // 4,), device="npu", dtype=torch.int32)
            sum_out = torch.empty((), device="npu", dtype=torch.int32)
            torch.sum(flush, dim=(0,), dtype=torch.int32, out=sum_out)
        return original_collect(
            call,
            group,
            torch_module,
            config,
            prefix,
            directory,
            bs,
            method="legacy-read",
            flush_buffer=flush,
            sum_out=sum_out,
            **kwargs,
        )

    def campaign_run(args, config, group):
        from deep_ep_experimental.megamoe.validation import collective_check

        block_digest = os.environ.get("DEEPEP_EP32_BLOCK_SHA256")
        collective_check(
            group, "EP32 execution package", None if block_digest else "missing block identity", block_digest
        )
        if os.environ.get("DEEPEP_MEGAMOE_BACKEND", "").strip().lower() == "ep32" and not backend._two_hosts(group):
            raise RuntimeError("EP32 override requires two contiguous 16-rank hosts")
        campaign = Campaign(args, config, group, options, torch, api)

        class Arena256Buffer(original_buffer):
            def __init__(self, *args, num_max_tokens_per_rank, **kwargs):
                # The packaged benchmark passes max(requested BS) here. Hold the
                # archived full-sweep arena constant while launch derives active BS from x.
                super().__init__(*args, num_max_tokens_per_rank=MAX_TOKENS, **kwargs)

        def capture_weights(*args, **kwargs):
            raw = original_make_weights(*args, **kwargs)
            checksum = hashlib.sha256()
            for pair in raw:
                for array in pair:
                    checksum.update(memoryview(array).cast("B"))
            campaign.weights_sha256 = checksum.hexdigest()
            return raw

        def capture_accuracy(
            config,
            rank,
            world,
            bs,
            output,
            counts,
            check_tokens,
            routing="balanced",
            cumulative_stats=None,
            *,
            group,
            golden_dir,
            input_kind,
        ):
            reports = original_accuracy(
                config,
                rank,
                world,
                bs,
                output,
                counts,
                check_tokens,
                routing,
                cumulative_stats,
                group=group,
                golden_dir=golden_dir,
                input_kind=input_kind,
            )
            directory = campaign.directory(bs)
            local = next(report for report in reports if report["rank"] == rank)
            record = dict(
                schema_version=1,
                case=campaign.case,
                rank=rank,
                bs=bs,
                input=input_kind,
                routing=routing,
                check_tokens=check_tokens,
                cpu_golden_passed=bool(local["passed"]),
                inputs=campaign.input_records[bs],
                output=save_tensor(directory, "output", output, "bf16le", torch),
                counts=save_tensor(directory, "counts", counts, "i32le", torch),
            )
            if cumulative_stats is not None:
                record["cumulative_counts"] = save_tensor(
                    directory, "cumulative_counts", cumulative_stats, "i32le", torch
                )
            write_json(directory / "bitwise.json", record)
            if options.check_replay and all(item["passed"] for item in reports):
                call = campaign.last_accuracy_call
                if (
                    call is None
                    or call[0] is not output
                    or call[4].get("cumulative_local_expert_recv_stats") is not cumulative_stats
                ):
                    raise RuntimeError(f"No matching public forward for EP32 ACLGraph capture at BS={bs}")
                replay = check_replay(torch, campaign.original_forward, group, *call, record)
                write_json(directory / "replay.json", replay)
                if not replay["all_ranks_passed"]:
                    raise RuntimeError(f"EP32 ACLGraph mismatch at BS={bs}; see {directory / 'replay.json'}")
            return reports

        api.SymmBuffer = Arena256Buffer
        api.fp8_fp4_mega_moe = campaign.forward
        reference.make_weights = capture_weights
        if args.mode == "accuracy":
            benchmark.accuracy = capture_accuracy
        try:
            return original_run(args, config, group)
        finally:
            api.SymmBuffer = original_buffer
            api.fp8_fp4_mega_moe = campaign.original_forward
            benchmark.accuracy = original_accuracy
            reference.make_weights = original_make_weights

    api._DEFAULT_TIMEOUT = 600
    backend.select_backend = ep32_backend
    performance.read_kernel_samples = precise_samples
    benchmark.collect_profile = flushed_collect
    benchmark.run = campaign_run
    sys.argv[1:] = remaining
    benchmark.main()


if __name__ == "__main__":
    main()
