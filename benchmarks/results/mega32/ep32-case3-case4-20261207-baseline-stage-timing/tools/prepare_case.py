"""Derive an isolated generic-benchmark case from the verified EP32 runner templates."""
import argparse
import hashlib
import json
from pathlib import Path

WORKSPACE = Path("/Users/bytedance/Documents/Trae-CN/temp_20261203_01")
TEMPLATE = Path("/tmp/mega32-five-20261207/cases/five-preflight-baseline-20261207")
OLD_CASE = "five-preflight-baseline-20261207"
OLD_MODES = '("fixed", "eager", "replay", "perf")'
NEW_MODES = '("perf", "accuracy")'

p = argparse.ArgumentParser()
p.add_argument("--case", required=True)
p.add_argument("--config", type=Path, required=True)
p.add_argument("--input", choices=("bf16", "fp8"), required=True)
p.add_argument("--port", type=int, required=True)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--variant-root", default="/data03/yy/my_megamoe/runtime/experiments/mega32-five-20261207/baseline")
p.add_argument("--timer", action="store_true", help="Use the timer-enabled build and pass --timer")
a = p.parse_args()
dest = a.root / a.case
dest.mkdir(parents=True, exist_ok=False)
art = WORKSPACE / "MEGA32_OPTIMIZATION_CASES_20261207" / "runs" / a.case


def swap(text, pairs, required=True):
    for old, new in pairs:
        assert old in text or not required, old
        text = text.replace(old, new)
    return text


common = [
    (str(TEMPLATE), str(dest)),
    ("/data03/yy/my_megamoe/runtime/runs/" + OLD_CASE, "/data03/yy/my_megamoe/runtime/runs/" + a.case),
    (OLD_CASE, a.case),
    ("/Users/bytedance/Documents/Trae-CN/temp_20261203_01/MEGA32_FIVE_VERSION_ARTIFACTS_20261207/cases/",
     str(WORKSPACE / "MEGA32_OPTIMIZATION_CASES_20261207" / "runs") + "/"),
    (OLD_MODES, NEW_MODES),
    ("30300", str(a.port)), ("30301", str(a.port + 1)), ("30302", str(a.port + 2)),
    ("/data03/yy/my_megamoe/runtime/experiments/mega32-five-20261207/baseline", a.variant_root),
]

for name in ("run_stage.sh", "namespace_run.sh", "detached_stage.sh", "deploy.py", "collect.py",
             "idle_gate.py", "precise_profile.py"):
    origin = Path("/tmp/mega32-cases-20261207/case_precise_profile.py") if name == "precise_profile.py" else TEMPLATE / name
    text = swap(origin.read_text(), common, required=False)
    if name in ("deploy.py", "watch.py"):
        assert str(dest) in text, name
    if name == "collect.py":
        assert str(art) in text and a.case in text, name
    if name == "run_stage.sh":
        text = swap(text, [
            ("0:fixed|1:fixed|0:eager|1:eager|0:replay|1:replay|0:perf|1:perf", "0:perf|1:perf|0:accuracy|1:accuracy"),
            ('"$root/baseline_timeout_600.py"', '"$root/case_entry.py"'),
        ])
        assert text.count('"$root/case_entry.py"') == 2
        if a.timer:
            text = swap(text, [('assert record["timer"] is False', 'assert record["timer"] is True'),
                               ('record[name]["path"].startswith(str(variant / "venv"))',
                                'record[name]["path"].startswith(str((variant / "venv").resolve()))')])
        start = text.index('args=("$mode" --input bf16')
        end = text.index("esac\n", start) + len("esac\n")
        timer_args = ' --timer --timer-ranks "$(cat "$root/timer_ranks")"' if a.timer else ''
        text = text[:start] + (
            'args=(--config "$root/case.json" --input "$(cat "$root/input_kind")" --mode "$mode"'
            f'{timer_args} --output-dir "$EP32_STAGE_OUT")\n'
            'if [[ "$mode" == accuracy ]]; then args+=(--golden-dir '
            '"/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207/golden"); fi\n'
        ) + text[end:]
        start = text.index("python - \"$STAGE\" \"$EP32_STAGE_OUT\" <<'BASELINE_SUMMARY'")
        end = text.index("\nBASELINE_SUMMARY\n", start) + len("\nBASELINE_SUMMARY\n")
        text = text[:start] + '''python - "$STAGE" "$EP32_STAGE_OUT" <<'CASE_SUMMARY'
import json, sys
from pathlib import Path
stage, output = Path(sys.argv[1]), Path(sys.argv[2])
for stdout in sorted(stage.glob("workers/*/attempt_0/*/stdout.log")):
    lines = stdout.read_text(errors="replace").splitlines()
    keep = [line for line in lines if line.startswith(("[PERF]", "[ACCURACY]", "[PROFILE]"))
            or "Error" in line or "Traceback" in line]
    print(json.dumps({"local_rank": stdout.parent.name, "tail": keep[-6:], "last_line": lines[-1:]},
                     ensure_ascii=False), flush=True)
for manifest in sorted(output.glob("rank_*/manifest.json"))[:1]:
    print(json.dumps({"backend": json.loads(manifest.read_text())["backend"]}), flush=True)
CASE_SUMMARY
''' + text[end:]
    elif name == "detached_stage.sh":
        text = swap(text, [("fixed|eager|replay|perf", "perf|accuracy")])
    elif name == "deploy.py":
        text = swap(text, [('"baseline_timeout_600.py", "idle_gate.py"', '"idle_gate.py"'),
                           ('"precise_profile.py", "candidate_entry.py")}',
                            '"precise_profile.py", "case_entry.py", "case.json", "input_kind", "timer_ranks")}')])
    (dest / name).write_text(text)

(dest / "case_entry.py").write_text(Path("/tmp/mega32-cases-20261207/case_entry.py").read_text())
(dest / "case.json").write_bytes(a.config.read_bytes())
(dest / "input_kind").write_text(a.input + "\n")
(dest / "timer_ranks").write_text("0,8,16,24\n")
record = dict(case=a.case, config=a.config.name, config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
              input=a.input, port=a.port, local=str(dest), artifacts=str(art),
              remote_run="/data03/yy/my_megamoe/runtime/runs/" + a.case,
              remote_results="/data03/yy/my_megamoe/runtime/results/" + a.case)
(dest / "case-meta.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
