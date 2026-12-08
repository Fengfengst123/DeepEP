#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  bash first_pass.sh [--dry-run] accuracy case3|case4 CANDIDATE BS RUN_PREFIX
  bash first_pass.sh [--dry-run] perf case3|case4 CANDIDATE BS RUN_PREFIX --accuracy-verified

CANDIDATE is V, R, W, G, V+W or R+W. G requires case4 BS8.
Set WORK, NODE_RANK, MASTER_ADDR, DATA_ADDR, TORCH_PORT and SHMEM_PORT.
Use the same arguments and port bases on both hosts, with NODE_RANK 0 or 1.
Reserve two consecutive ports per base for accuracy, or four per base for perf.
Run collect and check_accuracy.py --require-replay before confirming perf.
If one host fails a block, stop the other helper before retrying with a new prefix.
USAGE
}

fail() { printf '%s\n' "$*" >&2; exit 2; }

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
dry_run=false
if [[ ${1:-} == --dry-run ]]; then dry_run=true; shift; fi
if (( $# < 5 )); then usage >&2; exit 2; fi
stage=$1 case_name=$2 candidate=$3 bs=$4 prefix=$5
shift 5
case "$stage" in
    accuracy)
        (( $# == 0 )) || fail "Unexpected arguments for accuracy"
        blocks=(a b)
        variants=(A "$candidate")
        ;;
    perf)
        [[ $# == 1 && $1 == --accuracy-verified ]] || fail "Collect both accuracy blocks and pass check_accuracy.py --require-replay before using --accuracy-verified"
        blocks=(a1 b1 b2 a2)
        variants=(A "$candidate" "$candidate" A)
        ;;
    *) fail "Stage must be accuracy or perf" ;;
esac
case "$case_name" in case3|case4) ;; *) fail "Choose case3 or case4" ;; esac
case "$candidate" in V|R|W|G|V+W|R+W) ;; *) fail "Choose V, R, W, G, V+W or R+W" ;; esac
case "$bs" in 1|8|16|32|48|64|72|96|128|192|256) ;; *) fail "Choose one supported batch size" ;; esac
if [[ $candidate == G && ( $case_name != case4 || $bs != 8 ) ]]; then fail "G requires case4 BS8"; fi
[[ $prefix =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]{0,88}$ ]] || fail "Use a fresh run prefix of up to 89 letters, digits, dots, underscores, pluses or hyphens, starting with a letter or digit"

: "${WORK:?Set WORK}" "${NODE_RANK:?Set NODE_RANK}" "${MASTER_ADDR:?Set MASTER_ADDR}" "${DATA_ADDR:?Set DATA_ADDR}"
: "${TORCH_PORT:?Set TORCH_PORT}" "${SHMEM_PORT:?Set SHMEM_PORT}"
[[ $NODE_RANK == 0 || $NODE_RANK == 1 ]] || fail "NODE_RANK must be 0 or 1"
[[ $TORCH_PORT =~ ^[0-9]{1,5}$ && $SHMEM_PORT =~ ^[0-9]{1,5}$ ]] || fail "Set decimal TORCH_PORT and SHMEM_PORT bases"
torch_base=$((10#$TORCH_PORT)) shmem_base=$((10#$SHMEM_PORT))
torch_last=$((torch_base + ${#blocks[@]} - 1)) shmem_last=$((shmem_base + ${#blocks[@]} - 1))
(( torch_base >= 1024 && shmem_base >= 1024 && torch_last <= 65535 && shmem_last <= 65535 )) || fail "All allocated ports must be in [1024,65535]"
(( torch_last < shmem_base || shmem_last < torch_base )) || fail "Torch and SHMEM port ranges overlap"

suite=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
experiment="$case_name-${candidate,,}"
if ! $dry_run; then
    for variant in A "$candidate"; do
        [[ -x "$WORK/venv/$variant-off/bin/python" ]] || fail "Missing executable $WORK/venv/$variant-off/bin/python"
        [[ -f "$WORK/build/$variant-off/build.json" ]] || fail "Missing $WORK/build/$variant-off/build.json"
    done
    if [[ $stage == accuracy && ! -d "$WORK/golden" ]]; then fail "Missing Golden directory $WORK/golden"; fi
    for block in "${blocks[@]}"; do
        run_dir="$WORK/runs/$prefix-$stage-$block/node$NODE_RANK"
        [[ ! -e $run_dir && ! -L $run_dir ]] || fail "Run directory already exists: $run_dir"
    done
fi

for i in "${!blocks[@]}"; do
    variant=${variants[i]} block=${blocks[i]}
    cmd=("$WORK/venv/$variant-off/bin/python" -I "$suite/run_case.py" node
        --build "$WORK/build/$variant-off" --variant "$variant" --runs "$WORK/runs"
        --jit-dir "$WORK/jit/node$NODE_RANK/$variant-off"
        --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --data-addr "$DATA_ADDR"
        --master-port "$((torch_base + i))" --shmem-port "$((shmem_base + i))"
        --case "$case_name" --bs "$bs" --input bf16 --routing balanced --experiment "$experiment"
        --run-id "$prefix-$stage-$block" --stage "$stage")
    if [[ $stage == accuracy ]]; then
        cmd+=(--golden-dir "$WORK/golden" --check-replay)
    else
        cmd+=(--arm "${block^^}")
    fi
    if $dry_run; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
    else
        "${cmd[@]}"
    fi
done

if [[ $stage == accuracy && $dry_run == false ]]; then
    printf 'Collect %s-accuracy-a and %s-accuracy-b on the same host and verify them with check_accuracy.py --require-replay.\n' "$prefix" "$prefix"
fi
