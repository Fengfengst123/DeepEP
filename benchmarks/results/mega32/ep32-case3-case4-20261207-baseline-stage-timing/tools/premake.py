"""Upload both case configs and pre-generate per-host Golden references with CPUs only."""
import subprocess
import sys
from pathlib import Path

WORK = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_OPTIMIZATION_CASES_20261207")
BASE = "/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5",
       "-o", "ServerAliveCountMax=2", "-o", "ControlMaster=no", "-o", "ControlPath=none"]

SCRIPT = r'''#!/usr/bin/env bash
set -u
base=/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207
source /data03/yy/my_megamoe/deepep_env.sh
source /data03/yy/my_megamoe/runtime/experiments/mega32-five-20261207/baseline/venv/bin/activate
cd /data03/yy/my_megamoe
status=$base/golden-status-nodeNODE.txt
: > "$status"
for c in case3 case4; do
    python -m deep_ep_experimental.megamoe.golden --config "$base/config/$c.json" --ep-size 32 --ranks RANGES \
        --golden-dir "$base/golden" --input bf16 --workers 4 > "$base/golden-$c-nodeNODE.log" 2>&1
    echo "$c exit=$?" >> "$status"
done
echo done >> "$status"
'''

for node in (0, 1):
    container = f"my_megamoe_node{node}"
    ssh = SSH + [f"ubx{node + 1}"]
    for name in ("case3.json", "case4.json"):
        subprocess.run(ssh + [f"docker exec -i {container} bash -c 'mkdir -p {BASE}/config && cat > {BASE}/config/{name}'"],
                       input=(WORK / name).read_bytes(), check=True, timeout=60)
    script = SCRIPT.replace("NODE", str(node)).replace("RANGES", "0-15" if node == 0 else "16-31")
    subprocess.run(ssh + [f"docker exec -i {container} bash -c 'cat > {BASE}/premake_golden.sh && chmod 755 {BASE}/premake_golden.sh'"],
                   input=script.encode(), check=True, timeout=60)
    subprocess.run(ssh + [f"docker exec {container} rm -f {BASE}/config/.share-probe"], check=True, timeout=30)
    subprocess.run(ssh + [f"docker exec -d {container} bash {BASE}/premake_golden.sh"], check=True, timeout=30)
    print({"node": node, "event": "golden_generation_started", "ranks": "0-15" if node == 0 else "16-31"})
