"""Average PipeUtilization columns of the MegaMoE kernel over rounds 16-30 for every batch size."""
import argparse
import csv
import io
import json
import statistics
import tarfile
from decimal import Decimal
from pathlib import Path

WORKSPACE = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01")
FIELDS = ("Duration(us)", "aic_mac_time(us)", "aic_scalar_time(us)", "aic_mte1_time(us)", "aic_mte2_time(us)",
          "aic_mte3_time(us)", "aic_fixpipe_time(us)", "aiv_vec_time(us)", "aiv_scalar_time(us)",
          "aiv_mte2_time(us)", "aiv_mte3_time(us)", "cube_utilization(%)")

p = argparse.ArgumentParser()
p.add_argument("--case", required=True)
p.add_argument("--mode", default="perf")
a = p.parse_args()
art = WORKSPACE / "MEGA32_OPTIMIZATION_CASES_20261207" / "runs" / a.case
values, samples = {}, {}

for node in (0, 1):
    with tarfile.open(art / "archives" / f"node{node}-{a.mode}.tgz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not member.isfile() or parts[0] != a.mode or not member.name.endswith("kernel_details.csv"):
                continue
            rank, bs = int(parts[1].split("_")[1]), int(parts[2].split("_")[1])
            with tar.extractfile(member) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))
            mega = [row for row in rows if "megamoe" in (row["Name"] or "").replace("_", "").lower()]
            mega.sort(key=lambda row: Decimal(row["Start Time(us)"].strip()))
            assert len(mega) == 30, (rank, bs, len(mega))
            samples.setdefault(bs, {})[rank] = [float(row["Duration(us)"]) for row in mega]
            for row in mega[15:]:
                for field in FIELDS:
                    values.setdefault(bs, {}).setdefault(field, []).append(float(row[field]))

result = {}
for bs, columns in sorted(values.items(), key=lambda item: int(item[0])):
    assert sorted(samples[bs]) == list(range(32)), bs
    duration = statistics.mean(columns["Duration(us)"])
    result[bs] = dict(ranks=32, rounds="16-30", kernel_mean_us=duration,
                      rank_mean_min_us=min(statistics.mean(row[15:]) for row in samples[bs].values()),
                      rank_mean_max_us=max(statistics.mean(row[15:]) for row in samples[bs].values()),
                      pipes={field: dict(mean_us=statistics.mean(columns[field]),
                                         pct_of_kernel=statistics.mean(columns[field]) / duration * 100)
                             for field in FIELDS[1:]})
(art / f"{a.mode}-pmu-summary.json").write_text(json.dumps(result, indent=2) + "\n")
for bs, item in result.items():
    print(f"BS={bs:>3} kernel={item['kernel_mean_us']:8.3f}us rank-mean[{item['rank_mean_min_us']:.1f},"
          f"{item['rank_mean_max_us']:.1f}] " + " ".join(
              f"{field.split('_time')[0].replace('aic_', 'AIC-').replace('aiv_', 'AIV-')}="
              f"{item['pipes'][field]['pct_of_kernel']:5.1f}%"
              for field in FIELDS[1:-1]) + f" cube={item['pipes'][FIELDS[-1]]['mean_us']:.1f}")
