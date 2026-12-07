"""Summarize a complete capture stored in the archives of one case, even if its stage later aborted."""
import csv
import io
import json
import math
import statistics
import sys
import tarfile
from decimal import Decimal
from pathlib import Path

WORK = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_OPTIMIZATION_CASES_20261207")
case, output = sys.argv[1], sys.argv[2]
FIELDS = ("Duration(us)", "aic_mac_time(us)", "aic_scalar_time(us)", "aic_mte1_time(us)", "aic_mte2_time(us)",
          "aiv_vec_time(us)", "aiv_scalar_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)")
samples, values = {}, {}
for node in (0, 1):
    with tarfile.open(WORK / "runs" / case / "archives" / f"node{node}-perf.tgz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if member.isfile() and parts[0] == "perf" and member.name.endswith("kernel_details.csv"):
                rank, bs = int(parts[1].split("_")[1]), int(parts[2].split("_")[1])
                rows = list(csv.DictReader(io.TextIOWrapper(tar.extractfile(member), encoding="utf-8-sig", newline="")))
                mega = [row for row in rows if "megamoe" in (row["Name"] or "").replace("_", "").lower()]
                mega.sort(key=lambda row: Decimal(row["Start Time(us)"].strip()))
                samples.setdefault(bs, {})[rank] = [float(row["Duration(us)"].strip()) for row in mega]
                for row in mega[15:]:
                    values.setdefault(bs, []).append({key: float(row[key]) for key in FIELDS})


def percentile(items, q):
    ordered = sorted(items)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


result = {}
for bs, ranks in sorted(samples.items()):
    assert sorted(ranks) == list(range(32)), (bs, sorted(ranks))
    counts = min(len(row) for row in ranks.values())
    rounds = [max(ranks[rank][index] for rank in range(32)) for index in range(15, counts)]
    duration = statistics.mean(row["Duration(us)"] for row in values[bs])
    result[bs] = dict(ranks=32, rounds_used=f"16-{counts}", p50_us=percentile(rounds, 50), p95_us=percentile(rounds, 95),
                      mean_us=statistics.mean(rounds), rank_mean_min_us=min(statistics.mean(row[15:counts]) for row in ranks.values()),
                      rank_mean_max_us=max(statistics.mean(row[15:counts]) for row in ranks.values()),
                      pipes_pct={key: statistics.mean(row[key] for row in values[bs]) / duration * 100 for key in FIELDS[1:]})
    print(json.dumps(dict(bs=bs, **{key: (round(value, 3) if isinstance(value, float) else value)
                                   for key, value in result[bs].items() if key != "pipes_pct"})))
    print("  pipes % of kernel:", {key.replace("_time(us)", ""): round(value, 1) for key, value in result[bs]["pipes_pct"].items()})
(WORK / output).write_text(json.dumps(dict(
    source=f"archives of {case}", metric="MegaMoE kernel Duration(us); max across 32 ranks per round; rounds 16-30",
    result=result), indent=2) + "\n")
