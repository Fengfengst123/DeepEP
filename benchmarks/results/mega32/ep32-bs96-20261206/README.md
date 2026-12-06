# MegaMoE EP32 BS96 · 2026-12-06

This directory archives real on-device measurements, not the generic benchmark
schema_version=1 protocol. The wave7 candidate was **not accepted**.

- [Current validated baseline](MEGA32_CURRENT_PERFORMANCE_20261206.md): p50 304.578 µs,
  p95 313.315 µs, 32 ranks × 30 formal samples, platform ERROR=0.
- [Profiling and optimization analysis](MEGA32_BOTTLENECK_ANALYSIS_20261206.md):
  96 internal timer captures. All 28 AIC lanes' initial Dispatch-ready wait
  intersection has median 21.856 µs; the selected producer's final-wave
  activation-ready wait has median 14.229 µs.
- [Stage timeline](MEGA32_STAGE_TIMELINE_20261206.png),
  [wait distributions](MEGA32_WAIT_BREAKDOWN_20261206.png),
  [ABBA comparison](MEGA32_OPTIMIZATION_ABBA_20261206.png).

Shape: BF16 BS96/H5120/I2304/E416/Top-K6; native FP8 shared expert; balanced
routing; seed20261029; clamp10. Original source:
[`2a8d38c1ba47dfa31740e9908367f03a80975814`](https://github.com/Fengfengst123/DeepEP/tree/2a8d38c1ba47dfa31740e9908367f03a80975814).

## Optimization screening

Every block has 32 × 30 complete kernel samples. Primary statistics use rounds
16–30 and the maximum duration over 32 ranks per corresponding local round.

| Block | Wave | p50 (µs) | p95 (µs) | Platform ERROR | Strict audit |
|---|---:|---:|---:|---:|---|
| A1 | 5 | 307.584 | 314.0493 | 0 | Passed |
| B1 retry | 7 | 305.898 | 310.2653 | 8 | Reference only |
| B2 | 7 | 307.785 | 312.52 | 10 | Reference only |
| A2 | 5 | 307.286 | 313.38 | 10 | Reference only |

The first B1 capture (ERROR=6) is retained separately. Reference p50 changes:
AB reduction 0.55%, BA increase 0.16%. These do not establish a stable speedup.
Both candidate and original-return captures encountered profiler diagnostic
`DmsGetFaultEvent ret=87`; the complete standard ABBA was not admissible.
The wave7 fixed-input CPU golden passed all 32 ranks. The candidate did not
enter three-group repeated ABBA or long eager/replay acceptance.

## Evidence archives

Extract each archive **in this directory** to restore its relative evidence tree:

```bash
tar -xzf raw_profiler_exports.tar.gz
tar -xzf raw_timer_repeat_0.tar.gz
tar -xzf raw_timer_repeat_1.tar.gz
tar -xzf raw_timer_repeat_2.tar.gz
tar -xzf decoded_timer_events.tar.gz
```

The profiler archive contains CSV, trace_view and profiler configuration for
192 rank captures: the five optimization attempts and the validated baseline.
Each timer archive contains 32 byte-exact numerical buffers and observation
records; decoded events/summaries cover all 96 captures.

Human-readable reports, CSV/JSON samples, strict audits, error context, build
identities and the candidate patch are included separately. Multi-gigabyte
platform log archives, weight banks, wheels and caches remain on the servers.
Machine paths, host addresses and export directory names are anonymized;
numeric JSON lexemes and numeric CSV cells are unchanged. Raw numerical timer
buffers are unchanged. [FILE_MANIFEST.json](FILE_MANIFEST.json) records source
and published SHA-256 values, archive members and transformations.

The bundle was assembled from results collected from both servers and is
committed/pushed from the server in a separate worktree. Baseline source,
installed libraries, JIT objects and global topology remain unchanged.
