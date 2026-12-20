# Nanbeige4.3-3B initialization on Edge-LLM

**Exploratory investigation, 2026-12-20.** The paired TensorRT engines
later generated short replies with [on-demand INT4 embeddings](lowmem/INT4.md).
One reply diverged from standalone decoding. Do not load the pair on this board.
The tests below inspect metadata and isolate the reader. They do not
start an inference runtime.

## Where memory goes

In [Edge-LLM v0.12.1](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/23aa9e4da4a549f15cf0357e0ab1b1d26071132e/cpp),
`runtime/modelArtifacts.cpp` prepares the target weights and embedding,
loads and validates the base engine, then prepares the draft while the
target remains live. Each `ExternalWeightManager` reserves one destination
buffer on the GPU with 256-byte alignment between tensors. Its views
receive transformed weights directly. The target's two passes reuse the
same 22 blocks of weights and keep 44 separate KV states.

These are selected allocations for the [FP8 embedding variant](README.md#paired-build-only)
at batch one and 512 KV positions. Sizes come from generated binding
metadata, sidecar headers and an earlier initialization log. They are
allocation requests. They cannot establish peak physical RAM use.

| Allocation | MiB | Evidence |
|---|---:|---|
| Base weights | 1,799.67 | 355 bindings, matches log |
| FP8 embedding with scale | 486.75 | Separate device table |
| Draft weights | 796.07 | 116 bindings, matches log |
| Target and draft FP16 KV | 88 + 10 | 44 and 5 layers, matches log |
| Two selector codebooks | 162.25 | Two FP16 arrays of 166,144 × 256 |
| Shared execution workspace | 28.65 | Larger of the two engine requirements |
| **Accounted subtotal** | **3,371.39** | Excludes other allocations |

The draft already includes **250.98 MiB** for another copy of the target's
output projection and scales. `checkpoint_source: target` selects which
checkpoint to read. The destination belongs to the draft. Both bindings
use the same transform metadata as the base. The draft also includes a
180 MiB FP32 projection (`fc.weight`) converted from 90 MiB of FP16.
`runtime/decoding/dflashV2Stages.cpp` loads the selector separately.
CUDA and TensorRT overhead, tokenizer, pipeline and sampling buffers,
file cache and other host processes remain outside the subtotal.

The last message before the stalled retry was base weight validation.
There was no completed draft preparation report. The relevant interval
includes base certification, draft indexing, allocation and transforms.
The logs cannot distinguish these steps. KV and selector allocation
occur later. Reducing context alone would leave this earlier work intact.

## Temporary copies

`runtime/weight/checkpointReader.cpp` maps the file privately with write
access. It registers page-aligned source ranges with CUDA. The GPTQ
output projection uses the packed weight and zero points together.
The identity copy path uses 32 MiB windows, which do not apply to this
transform. After synchronization, the loader unregisters each range and
discards the mapped pages using `MADV_DONTNEED`.

An isolated test on JetPack 7.2, L4T R39.2.2, CUDA 13.2, MAXN_SUPER
compared the stock reader with a temporary build using a read-only file
mapping and `cudaHostRegisterReadOnly`. The device reported support for
that flag. Three stock runs bracketed two read-only runs. Each checked a
base head, the draft projection and a second head read for the draft.
All 15 checks copied the complete source tensors through a 1 MiB CUDA
buffer and matched the mapped bytes. No engine or destination arena was
present.

| Source range | Registered bytes | Stock anonymous KiB | Read-only anonymous KiB |
|---|---:|---:|---:|
| Packed head and zero points, each load | 257,196,032 | 251,168 | 0 |
| Draft projection | 94,375,936 | 92,164 | 0 |

Every repetition gave the same `Anonymous` and `Private_Dirty` values in
the checkpoint mapping's `/proc/self/smaps` entry. These two counters
describe the same pages. Stock anonymous pages persisted through
unregistration and fell to zero after discard. The ranges were sequential.
Read-only registration retained the file-backed pages in RAM while in
use. The observed 245.28 MiB difference is specific to private pages.
No whole-system saving or successful paired inference follows from it.

## Reproduction

Use the existing [port](README.md) outputs and the pinned native build.
Set `EDGE` and `OUT` as in that guide. Inspect the FP8 bundle without
loading CUDA or reading weight payloads. The script reports the first
five rows of the allocation table, excluding the runtime workspace.

```bash
python3 inspect_init.py "$OUT/paired8"
```

On an idle device, use a new absolute output directory outside Git.
The build script compiles two probes against the same library and only
edits a temporary copy of the reader. The loop checks available memory
before each process and serializes access with a lock. Only the converted
checkpoints are needed for this step.

```bash
set -eu
export EDGE OUT
export PROBE_OUT="$OUT/reader-probes"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$EDGE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash build_reader_probe.sh
(
  flock -n 9
  for name in stock-1 readonly-1 stock-2 readonly-2 stock-3; do
    free -h
    "$PROBE_OUT/${name%-*}" "$OUT/int4" "$OUT/draft4" > "$PROBE_OUT/$name.csv"
  done
) 9>/tmp/inference-hillclimb.lock
```

Check the five stages per range and require successful process exit.
Read-only mapping requires immutable source files throughout the load.
The probe checks mapped reads only. Full transform equivalence, source
lifetime and fallback on unsupported devices need separate validation
before changing the runtime. Sharing the output projection would also
require both engines to retain a valid reference to the same device
allocation for their full lifetimes.
