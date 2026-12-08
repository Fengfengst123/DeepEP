#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "usage: bash build_variant.sh OUT_DIR A|V|R|W|G|V+W|R+W off|on /path/to/venv/bin/python" >&2
    exit 2
fi
suite=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
git_clean() {
    env -u LD_LIBRARY_PATH -u LD_PRELOAD git "$@"
}
repo=$(git_clean -C "$suite" rev-parse --show-toplevel)
out=$(realpath -m -- "$1")
variant=$2
timer=$3
python=$4
baseline=2a8d38c1ba47dfa31740e9908367f03a80975814

case "$variant" in
    A) patches=() ;;
    V) patches=(V-batch-compact-plan.patch) ;;
    R) patches=(R-defer-compact-plan.patch) ;;
    W) patches=(W-batch-combine-metadata.patch) ;;
    G) patches=(G-wave7-case4-bs8.patch) ;;
    V+W) patches=(V-batch-compact-plan.patch W-batch-combine-metadata.patch) ;;
    R+W) patches=(R-defer-compact-plan.patch W-batch-combine-metadata.patch) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
case "$timer" in
    off) export DEEPEP_MEGAMOE_TIMER=OFF ;;
    on) export DEEPEP_MEGAMOE_TIMER=ON ;;
    *) echo "Timer mode must be off or on" >&2; exit 2 ;;
esac
if [[ "$python" != /* || ! -x "$python" ]]; then
    echo "Pass the absolute path to the prepared experiment venv's Python" >&2
    exit 2
fi
"$python" -I -c 'import sys; import torch, torch_npu; sys.exit("Use an isolated venv") if sys.prefix == sys.base_prefix else None'
if [[ -e "$out" ]]; then
    echo "Choose a new build directory: $out" >&2
    exit 2
fi
mkdir -p -- "$out"
exec > >(tee "$out/build.log") 2>&1

git_clean -C "$repo" worktree add --detach "$out/src" "$baseline"
cd -- "$out/src"
if [[ $(git_clean config --bool core.sparseCheckout) == true ]]; then
    git_clean sparse-checkout disable
fi
baseline_sdk="$(dirname -- "$out")/A-off/src/third-party/shmem/install/shmem"
if [[ -z ${SHMEM_ROOT:-} && "$out" != "$(dirname -- "$out")/A-off" && -f "$baseline_sdk/deepep-sdk.json" ]]; then
    export SHMEM_ROOT="$baseline_sdk"
fi
for patch in "${patches[@]}"; do
    git_clean apply --check --whitespace=error-all "$suite/patches/$patch"
    git_clean apply --whitespace=error-all "$suite/patches/$patch"
done
git_clean diff --check
git_clean diff --binary > "$out/source.patch"
git_clean submodule update --init --recursive -- third-party/deep_jit third-party/fmt
if [[ -z ${CATLASS_ROOT:-} ]]; then
    git_clean submodule update --init --recursive -- third-party/catlass
    export CATLASS_ROOT="$PWD/third-party/catlass"
fi
export PYTHON="$python" DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON DEEPEP_BUILD_EP_GMM_FUSED=OFF
bash experiments/megamoe/scripts/build.sh --rdma-backend HNS_1825

shopt -s nullglob
wheels=(dist/build-*/ascend_deepep-*.whl)
if [[ ${#wheels[@]} -ne 1 ]]; then
    echo "Expected one wheel in this fresh build tree, got ${#wheels[@]}" >&2
    exit 1
fi
wheel="$out/$(basename -- "${wheels[0]}")"
cp -- "${wheels[0]}" "$wheel"
"$python" -I - "$out" "$wheel" "$baseline" "$variant" "$timer" <<'PY'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

root, wheel = map(Path, sys.argv[1:3])

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

with zipfile.ZipFile(wheel) as archive:
    info = json.loads(archive.read("deep_ep/_build_info.json"))

record = {
    "schema_version": 1,
    "baseline": sys.argv[3],
    "variant": sys.argv[4],
    "timer_enabled": sys.argv[5] == "on",
    "wheel": wheel.name,
    "wheel_sha256": sha(wheel),
    "patch_sha256": sha(root / "source.patch"),
    "sgid": info["megamoe"].get("hns_sgid_index", 1),
    "cann": info["cann"],
    "catlass": info["megamoe"]["catlass"],
    "shmem_revision": info["shmem"]["revision"],
    "hns_1825_pi_on_chip": info["shmem"]["build"]["hns_1825_pi_on_chip"],
}
if info["megamoe"]["timer"] != record["timer_enabled"] or info["shmem"]["rdma_backend"] != "HNS_1825":
    raise ValueError("Built wheel metadata does not match timer mode or SHMEM backend")
(root / "build.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
PY
