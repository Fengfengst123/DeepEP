"""Summarize timer families per rank and batch size from raw device timer buffers (server side, CPU only)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from deep_ep_experimental.megamoe.timer import protocol as p
from deep_ep_experimental.megamoe.timer.breakdown import compact_events
from deep_ep_experimental.megamoe.timer.trace_parser import event_family, merge_intervals

root = Path(sys.argv[1])
output = {}
for path in sorted(root.rglob("*npu_time.bin")):
    rank = int(path.name.split("rank_")[1].split("_")[0])
    names = (path.parent.parent.name, path.parent.name, path.name)
    bs = next(int(name.split("_")[1]) for name in names if name.startswith("bs_"))
    events = compact_events(np.fromfile(path, dtype="<i8"), rank)
    families = defaultdict(list)
    for event in events:
        families[event_family(event["name"])].append(event)
    origin = min(event["start_cycle"] for event in events)
    end = max(event["end_cycle"] for event in events)
    record = {}
    for family, items in families.items():
        intervals = merge_intervals((event["start_cycle"], event["end_cycle"]) for event in items)
        record[family] = dict(
            count=len(items), cores=len({(event["group_id"], event["sub_id"]) for event in items}),
            first_us=(min(event["start_cycle"] for event in items) - origin) / p.CYCLE_TO_US,
            last_us=(max(event["end_cycle"] for event in items) - origin) / p.CYCLE_TO_US,
            merged_us=sum(stop - start for start, stop in intervals) / p.CYCLE_TO_US,
            longest_us=max(stop - start for start, stop in intervals) / p.CYCLE_TO_US)
    output[f"rank_{rank}/bs_{bs}"] = dict(span_us=(end - origin) / p.CYCLE_TO_US, families=record)
target = root / "timer-family-summary.json"
if root.name in ("perf", "timer-raw"):
    target.write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
print("TIMER_SUMMARY_JSON=" + json.dumps(output, sort_keys=True))
