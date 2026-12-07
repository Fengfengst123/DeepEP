"""Consolidate the completed baseline stages of one campaign into a single table."""
import json
import subprocess
import sys
from pathlib import Path

WORK = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_OPTIMIZATION_CASES_20261207")
ROOT = Path("/tmp/mega32-cases-20261207")

events = []
for path in sys.argv[1:]:
    for line in Path(path).read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "event" in event:
            events.append(event)
done = [event for event in events if event.get("event") == "stage_complete"]
perf, accuracy, pending = [], [], []
for event in done:
    art = WORK / "runs" / event["case"]
    record = json.loads((art / f"{event['mode']}-summary.json").read_text())
    platforms = {node["platform_error_lines"] for node in record["nodes"]}
    if event["mode"] == "perf":
        subprocess.run([sys.executable, str(ROOT / "pmu_summary.py"), "--case", event["case"]],
                       check=True, stdout=subprocess.DEVNULL)
        pipes = json.loads((art / "perf-pmu-summary.json").read_text())
        for bs, item in sorted(record["summary"].items(), key=lambda element: int(element[0])):
            perf.append(dict(case=event["label"].split("-")[0], input=event["label"].split("-")[1], bs=int(bs),
                             p50_us=item["p50_us"], p95_us=item["p95_us"], mean_us=item["mean_us"],
                             rank_mean_us=item["rank_mean_us"], cv_pct=item["cv_pct"],
                             platform_error_lines=sorted(platforms),
                             pipes={field: round(value["pct_of_kernel"], 1)
                                    for field, value in pipes[bs]["pipes"].items()}))
    else:
        for bs, item in sorted(record["summary"].items(), key=lambda element: int(element[0])):
            accuracy.append(dict(case=event["label"].split("-")[0], input=event["label"].split("-")[1], bs=int(bs),
                                 ranks_passed=item["ranks_passed"], platform_error_lines=sorted(platforms)))
for event in events:
    if event.get("event") == "stage_failed":
        pending.append(event)
result = dict(metric="MegaMoE kernel Duration(us); max across 32 ranks per round; rounds 16-30",
              perf=perf, accuracy=accuracy, failed_stages=pending)
(WORK / "BASELINE_SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"{'case':6} {'input':5} {'BS':>4} {'p50 us':>9} {'p95 us':>9} {'rank mean':>10} {'CV%':>5} {'AIC scalar':>11} "
      f"{'AIC mac':>8} {'AIV scalar':>11} {'AIV mte2':>9} {'AIV vec':>8} {'errors':>6}")
for row in perf:
    pipes = row["pipes"]
    print(f"{row['case']:6} {row['input']:5} {row['bs']:>4} {row['p50_us']:9.2f} {row['p95_us']:9.2f} "
          f"{row['rank_mean_us']:10.2f} {row['cv_pct']:5.2f} {pipes['aic_scalar_time(us)']:11.1f} "
          f"{pipes['aic_mac_time(us)']:8.1f} {pipes['aiv_scalar_time(us)']:11.1f} {pipes['aiv_mte2_time(us)']:9.1f} "
          f"{pipes['aiv_vec_time(us)']:8.1f} {str(row['platform_error_lines']):>6}")
for row in accuracy:
    print(f"accuracy {row['case']} {row['input']} BS={row['bs']} ranks_passed={row['ranks_passed']}/32 "
          f"errors={row['platform_error_lines']}")
print(f"failed stages: {len(pending)}")
