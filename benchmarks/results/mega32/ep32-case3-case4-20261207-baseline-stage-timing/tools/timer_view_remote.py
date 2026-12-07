import hashlib
import json
from pathlib import Path

experiments = Path("/data03/yy/my_megamoe/runtime/experiments")
source = experiments / "mega32-optimize-20261206"
view = experiments / "mega32-cases-20261207" / "timer-view"
assert (source / "timer-venv/bin/python").exists(), "timer venv missing"
identity = json.loads((source / "timer-build-identity.json").read_text())
assert identity["timer"] is True
committed = sorted((source / "timer-jit/cache").glob("*/.committed"))
assert len(committed) == 1, committed
cache = committed[0].parent
view.mkdir(parents=True, exist_ok=True)
(view / "build-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
record = dict(cache=str(cache), kernel_sha256=hashlib.sha256((cache / "kernel.o").read_bytes()).hexdigest())
(view / "jit-identity.json").write_text(json.dumps(record, indent=2) + "\n")
for name in ("venv", "jit"):
    link = view / name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(source / ("timer-" + name))
print(json.dumps(dict(view=str(view), cache=cache.name, kernel_sha256=record["kernel_sha256"],
                      core=identity["core_sha256"][:16], extension=identity["extension_sha256"][:16])))
