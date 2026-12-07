"""Run the stage-timer measurement for both target cases, retrying stages that fail during initialization."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/mega32-cases-20261207")
VIEW = "/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207/timer-view"
tag = time.strftime("%H%M%S")
for index, name in enumerate(("case3", "case4")):
    for attempt in range(1, 21):
        case = f"{name}-timer-{tag}-{attempt}"
        subprocess.run([sys.executable, str(ROOT / "prepare_case.py"), "--case", case,
                        "--config", str(ROOT / "configs" / f"{name}_timer.json"), "--input", "bf16",
                        "--port", str(31900 + index * 300 + attempt * 3), "--root", str(ROOT / "cases"),
                        "--variant-root", VIEW, "--timer"], check=True, stdout=subprocess.DEVNULL)
        try:
            result = subprocess.run([sys.executable, str(ROOT / "run_stage_remote.py"), "--case", case,
                                     "--mode", "perf", "--timer-post"])
        except subprocess.CalledProcessError as error:
            result = error
        summary = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_OPTIMIZATION_CASES_20261207/runs")
        summary = summary / case / "perf-summary.json"
        record = json.loads(summary.read_text()) if summary.is_file() else {}
        exits = [node["runner_exit"] for node in record.get("nodes", [])]
        if len(exits) == 2 and all(value == "0" for value in exits):
            print(json.dumps(dict(event="stage_complete", label=name, attempt=attempt, case=case)), flush=True)
            break
        print(json.dumps(dict(event="stage_retry", label=name, attempt=attempt, exits=exits,
                              controller_exit=getattr(result, "returncode", None))), flush=True)
        time.sleep(30)
    else:
        print(json.dumps(dict(event="stage_failed", label=name)), flush=True)
