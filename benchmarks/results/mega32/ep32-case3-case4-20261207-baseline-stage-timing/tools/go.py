"""Check that all 32 devices are healthy and idle; only then start the baseline campaign."""
import datetime
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/mega32-cases-20261207")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5",
       "-o", "ServerAliveCountMax=2", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
HEALTHY = re.compile(r"^\|\s*\d+\s*\|\s*Ascend950PR\s*\|\s*OK\b", re.M)


def status(node):
    command = SSH + [f"ubx{node + 1}", shlex.join(["docker", "exec", f"my_megamoe_node{node}", "bash", "-c",
                                                    "timeout --signal=TERM --kill-after=2s 40s npu-smi info"])]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    text = result.stdout.decode(errors="replace")
    return dict(node=node, healthy=len(HEALTHY.findall(text)), idle=text.count("No running processes found in NPU"),
                npu_smi_exit=result.returncode)


rows = [status(node) for node in (0, 1)]
ready = all(row["npu_smi_exit"] == 0 and row["healthy"] == 16 and row["idle"] == 16 for row in rows)
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(), all_32_idle=ready, nodes=rows)), flush=True)
if not ready:
    raise SystemExit(3)
tag = time.strftime("%H%M%S")
log = ROOT / f"campaign-{tag}.log"
script = "run_timer_campaign.py" if sys.argv[1:2] == ["timer"] else "run_campaign.py"
arguments = sys.argv[2:] if script == "run_timer_campaign.py" else sys.argv[1:]
with log.open("wb") as stream:
    process = subprocess.Popen([sys.executable, str(ROOT / script), *arguments],
                               stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
print(json.dumps(dict(event="campaign_started", pid=process.pid, log=str(log))), flush=True)
