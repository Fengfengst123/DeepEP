"""Run the baseline campaign for the two target cases, retrying stages that fail during initialization."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/mega32-cases-20261207")
WORK = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_OPTIMIZATION_CASES_20261207")
PLAN = [("case3", "case3", "bf16", "perf"), ("case4", "case4", "bf16", "perf"),
        ("case3", "case3", "fp8", "perf"), ("case4", "case4", "fp8", "perf"),
        ("case3", "case3", "bf16", "accuracy"), ("case4", "case4", "bf16", "accuracy")]
only = sys.argv[1:]
tag = time.strftime("%H%M%S")
for index, (name, config, kind, mode) in enumerate(PLAN):
    label = f"{name}-{kind}"
    if only and label not in only and f"{label}:{mode}" not in only:
        continue
    for attempt in range(1, 21):
        case = f"{name}-{kind}-{mode}-{tag}-{attempt}"
        port = 31600 + index * 300 + attempt * 3
        subprocess.run([sys.executable, str(ROOT / "prepare_case.py"), "--case", case,
                        "--config", str(WORK / f"{config}.json"), "--input", kind, "--port", str(port),
                        "--root", str(ROOT / "cases")], check=True, stdout=subprocess.DEVNULL)
        try:
            result = subprocess.run([sys.executable, str(ROOT / "run_stage_remote.py"), "--case", case, "--mode", mode])
        except subprocess.CalledProcessError as error:
            result = error
        summary = WORK / "runs" / case / f"{mode}-summary.json"
        record = json.loads(summary.read_text()) if summary.is_file() else {}
        exits = [node["runner_exit"] for node in record.get("nodes", [])]
        if len(exits) == 2 and all(value == "0" for value in exits):
            print(json.dumps(dict(event="stage_complete", label=label, mode=mode, attempt=attempt, case=case)), flush=True)
            break
        print(json.dumps(dict(event="stage_retry", label=label, mode=mode, attempt=attempt, exits=exits,
                              controller_exit=getattr(result, "returncode", None))), flush=True)
        time.sleep(30)
    else:
        print(json.dumps(dict(event="stage_failed", label=label, mode=mode)), flush=True)
