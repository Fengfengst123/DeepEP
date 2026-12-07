import hashlib
import json
from pathlib import Path

import torch

from deep_ep._native import require_native
from deep_ep_experimental.megamoe.api import _extension

variant = Path("/data03/yy/my_megamoe/runtime/experiments/mega32-cases-20261207/timer-view")
expected = json.loads((variant / "build-identity.json").read_text())
core, ext = require_native("runtime identity"), _extension()
record = {name: {"path": module.__file__, "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
          for name, module in (("core", core), ("extension", ext))}
record["timer"] = bool(ext.timer_enabled)
assert record["timer"] is True and not torch.npu.is_initialized()
for name in ("core", "extension"):
    assert record[name]["sha256"] == expected[name + "_sha256"], (name, record)
    assert record[name]["path"].startswith(str((variant / "venv").resolve())), record
jit = json.loads((variant / "jit-identity.json").read_text())
cache = Path(jit["cache"])
assert cache.is_dir() and (cache / ".committed").is_file()
assert hashlib.sha256((cache / "kernel.o").read_bytes()).hexdigest() == jit["kernel_sha256"]
print("timer identity ok", record["core"]["sha256"][:12], record["extension"]["sha256"][:12], cache.name[-12:])
