"""Wait for node one to return, restore its container, then start the campaign through the idle check."""
import datetime
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/mega32-cases-20261207")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
COUNT = "timeout --signal=TERM --kill-after=2s 40s npu-smi info | grep Ascend950PR | grep -c ' OK '"


def log(event, **fields):
    print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(), event=event, **fields)), flush=True)


def remote(command, timeout=60):
    try:
        result = subprocess.run(SSH + ["ubx2", command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout)
        return result.returncode, result.stdout.decode(errors="replace").strip()
    except subprocess.TimeoutExpired:
        return 124, ""


deadline = time.monotonic() + 6 * 60 * 60
while time.monotonic() < deadline:
    code, boot = remote("uptime -s", 30)
    if code == 0:
        log("node1_reachable", boot=boot)
        break
    time.sleep(60)
else:
    log("node1_still_unreachable")
    raise SystemExit(5)

for _ in range(30):
    code, count = remote(COUNT)
    if code == 0 and count == "16":
        log("node1_devices_healthy", healthy=16)
        break
    time.sleep(20)
else:
    log("node1_devices_not_healthy")
    raise SystemExit(6)

code, running = remote("docker inspect my_megamoe_node1 --format '{{.State.Running}}'", 30)
if running != "true":
    code, out = remote("docker start my_megamoe_node1", 120)
    log("container_start", exit=code, output=out)
code, topology = remote("sha256sum /var/run/ascend-topologyd/virtualTopology.xml | cut -c1-16")
for _ in range(12):
    code, count = remote(shlex.join(["docker", "exec", "my_megamoe_node1", "bash", "-c", COUNT]))
    if code == 0 and count == "16":
        break
    time.sleep(10)
log("container_devices", healthy=count, exit=code, topology_sha256_prefix=topology)

for _ in range(40):
    result = subprocess.run([sys.executable, str(ROOT / "go.py")])
    if result.returncode == 0:
        raise SystemExit(0)
    time.sleep(30)
log("no_idle_window")
raise SystemExit(4)
