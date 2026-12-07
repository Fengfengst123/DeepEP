"""Test-only parser: validate serial order with exact CSV decimal timestamps."""
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read_kernel_samples_precise(directory, iterations, original, *, require_read_sum=False):
    # Preserve original sample count, finite durations and duplicate checks.
    samples = original(directory, iterations, require_read_sum=False)
    if not require_read_sum:
        return samples
    sequence = []
    for path in sorted(Path(directory).rglob("kernel_details*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for number, raw in enumerate(csv.DictReader(stream), start=2):
                row = {k.strip(): (v or "").strip() for k, v in raw.items() if k is not None}
                name = " ".join(row.get(k, "") for k in ("Name", "Type", "Kernel Name"))
                normalized = name.replace("_", "").lower()
                kind = "mega" if "megamoe" in normalized else "reduce" if "reducesum" in normalized else None
                if kind is None:
                    continue
                try:
                    start, duration = (Decimal(row[k]) for k in ("Start Time(us)", "Duration(us)"))
                except (KeyError, InvalidOperation) as error:
                    raise ValueError(f"Invalid profiler timing {path}:{number}") from error
                if not start.is_finite() or not duration.is_finite() or start < 0 or duration <= 0:
                    raise ValueError(f"Nonfinite/negative/nonpositive timing {path}:{number}")
                sequence.append(dict(start=start, end=start + duration, kind=kind,
                                     device=row.get("Device_id"), stream=row.get("Stream ID"),
                                     file=str(path), row=number))
    sequence.sort(key=lambda item: item["start"])
    if (
        [s["kind"] for s in sequence] != ["reduce", "mega"] * iterations
        or len({s["device"] for s in sequence}) != 1
        or any(len({s["stream"] for s in sequence if s["kind"] == kind}) != 1
               for kind in ("reduce", "mega"))
        or any(s["device"] in (None, "") or s["stream"] in (None, "") for s in sequence)
        or any(left["end"] > right["start"] for left, right in zip(sequence, sequence[1:]))
    ):
        raise ValueError(f"{directory}: expected {iterations} alternating serial ReduceSum/MegaMoE pairs on one device with one stream per kind (Decimal validation)")
    exact = {(s["file"], s["row"]): s["start"] for s in sequence if s["kind"] == "mega"}
    for sample in samples:
        sample["start_us_decimal"] = str(exact[(sample["file"], sample["row"])])
    samples.sort(key=lambda sample: Decimal(sample["start_us_decimal"]))
    return samples
