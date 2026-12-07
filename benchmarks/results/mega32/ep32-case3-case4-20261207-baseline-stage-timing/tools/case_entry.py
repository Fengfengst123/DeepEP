"""Run the packaged MegaMoE benchmark with the audited legacy-read flush and exact CSV parsing."""
import torch

from deep_ep_experimental.megamoe import api, benchmark, performance
from precise_profile import read_kernel_samples_precise

api._DEFAULT_TIMEOUT = 600
original_reader = performance.read_kernel_samples
performance.read_kernel_samples = lambda directory, iterations, **options: read_kernel_samples_precise(
    directory, iterations, original_reader, **options
)
original_collect = benchmark.collect_profile
flush_state = {}


def flushed_collect(call, group, torch_module, config, prefix, directory, bs, **options):
    if not flush_state:
        flush = torch.zeros((256 * 1024**2 // 4,), device="npu", dtype=torch.int32)
        total = torch.empty((), device="npu", dtype=torch.int32)
        torch.sum(flush, dim=(0,), dtype=torch.int32, out=total)
        flush_state.update(flush=flush, total=total)
    return original_collect(
        call, group, torch_module, config, prefix, directory, bs,
        method="legacy-read", flush_buffer=flush_state["flush"], sum_out=flush_state["total"], **options
    )


benchmark.collect_profile = flushed_collect
benchmark.main()
