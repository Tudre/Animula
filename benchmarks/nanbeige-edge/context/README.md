# Nanbeige4.3-3B with DFlash2 on Orin Nano 8 GB

**728 input tokens passed twice.** That is the largest replicated prompt
in this exploratory component screen. A single 856-token run also passed.
The next launch at that size crossed the free swap guard during warmup.
Even the smaller 600-token profile failed once, so no size here is a safe
serving recommendation. An earlier paired load stalled this board for
about 91 minutes. Keep the pair experimental.

| Full prompt | FP16 KV slots | Combined KV MiB | Seed 743 | Seed 744 |
| ---: | ---: | ---: | --- | --- |
| 600 | 640 | 122.5 | 20/20 · 1,022 | stopped · 999 |
| 728 | 768 | 147 | 20/20 · 1,051 | 20/20 · 1,003 |
| 856 | 896 | 171.5 | 20/20 · 1,018 | stopped · 974 |
| 984 | 1,024 | 196 | stopped · 988 | untested |

Each cell gives exact measured lookups and minimum free swap in MiB.
A stop means SIGTERM during the first warmup, before any measured turn.
The 984-token suite reached only its 492-token warmup. A separate direct
984-token probe on the same profile stopped at 998 MiB without answering.
No OOM kills were observed. Each passing launch also answered both warmups.
Across seven launches, 80 of 140 scheduled measured turns ran, all correct.
The other 60 were never attempted. The first 728 run started with 5,656 MiB
available and the repeat with 4,821 MiB. Memory state varied between
processes. This screen cannot isolate the effect of length alone.

## Scope and budget

JetPack 7.2, L4T R39.2.2, CUDA 13.2, TensorRT 11.4.1.31, MAXN_SUPER.
The [custom v0.12.1 port](../README.md) uses the pinned BF16 target and
draft converted to group-128 INT4, [read-only checkpoint mappings and a
shared head](../lowmem/README.md), and [on-demand INT4 embeddings](../lowmem/INT4.md).
Graph capture was disabled. Both KV caches use FP16, with 44 target and
five draft layers consuming 196 KiB per position together.

Each profile reserves 32 output tokens and eight verification positions
for the DFlash2 block. Input includes all chat markers and instructions.
The first three builds set max input to the tested full prompt. The last
set it to 1,024. Budgeting 32 tokens does not test generating all 32.
The short identifiers exercise copying, not general reasoning or
equivalence to the standalone greedy decoder. These numbers do not
establish the model's architectural limit or apply to quantized KV.

## Protocol and evidence

Each fresh batch-one process runs a half-length cold request (seed + 100),
a full-length central lookup and 20 measured questions on the same full
21-record archive, stepping eight positions modulo 21. The first two
requests are excluded. Greedy, thinking off. Every passing profile shows
zero past length, exact query length, no pruning or reuse, active draft
proposals and exact identifiers after trimming whitespace with normal EOS.
At 728 tokens the measured requests accepted 557 of 560 draft proposals.
This highly predictable task favors speculation.

The idle GPU was exclusively reserved with profilers paused. The locked
watcher required 4,600 MiB available and 1,250 MiB free swap at launch.
It sampled memory about every 25 ms and stopped below 1,800 MiB available
or 1,000 MiB free swap, on mode change, a gap over 1.5 s, or elapsed time
over 60 s (300 s for builds). CPU, GPU, SoC and junction temperatures,
CPU policies, GPU and memory clocks and overcurrent counters were sampled
about every 0.5 s. OC3 rose in both 728 runs. Throttling remains unknown.
No process PSS attribution was attempted on this shared-memory host.

The [CSV](../../results/2026-12-20-nanbeige43-edgecontext.csv) reports
cold and measured target prefill forward GPU time only. Percentiles use
linear interpolation (type 7, n=20 per pass, descriptive p99). These
exclude draft work, generation and host overhead. No serving speed claim.
See the [reproduction guide](REPRODUCE.md) for the exact workload and
tokenizer checks.
