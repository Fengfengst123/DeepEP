import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from deep_ep_experimental.megamoe.timer import protocol as p
from deep_ep_experimental.megamoe.timer.breakdown import compact_events
from deep_ep_experimental.megamoe.timer.trace_parser import event_family

case, rank, families = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
for bs in (1, 32, 256):
    path = next(case.glob(f"**/bs_{bs}_rank_{rank}_npu_time.bin"))
    events = compact_events(np.fromfile(path, dtype="<i8"), rank)
    origin = min(event["start_cycle"] for event in events)
    print(f"== BS={bs} rank={rank} ==")
    for family in families:
        per_core = defaultdict(list)
        for event in events:
            if event_family(event["name"]) == family:
                per_core[(event["group_id"], event["core_type"], event["sub_id"])].append(event)
        rows = []
        for core, items in per_core.items():
            start = min(item["start_cycle"] for item in items)
            end = max(item["end_cycle"] for item in items)
            rows.append((core, (start - origin) / 1000, (end - origin) / 1000, len(items)))
        rows.sort(key=lambda row: row[0])
        print(family, "cores:", len(rows))
        for core, start, end, count in rows:
            print(f"  core={core[0]:>2} type={'AIC' if core[1] else 'AIV'}{core[2]} start={start:8.1f} end={end:8.1f} dur={end - start:7.1f} n={count}")
