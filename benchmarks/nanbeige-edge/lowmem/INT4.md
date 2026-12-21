# Nanbeige4.3-3B INT4 input embeddings

**Exploratory, 2026-12-20.** On-demand lookup let the custom DFlash2 pair
finish two short requests on an Orin Nano 8 GB. One output diverged from
the standalone target. The successful process came within 11 MiB of the
free swap cutoff. Keep paired loads off the 8 GB board given the
[previous stall](../INITIALIZATION.md). No serving defaults change.

## Storage and lookup

[The exporter](../embedding_int4.py) reads the original unscaled FP16 input
binding from the converted checkpoint. It uses the port's symmetric INT4
quantizer in groups of 128 consecutive channels per row. Each byte stores
the even channel in the low nibble. Subtract eight from each code and
multiply by its group's FP16 scale. The original checkpoint and TensorRT
plans stay intact. Only the new bundle drops the runtime embedding binding.

| Tensor | Shape | Bytes |
| --- | --- | ---: |
| `nanbeige_int4_g128` (U8) | 166144 × 1536 | 255197184 |
| `nanbeige_int4_scale` (FP16) | 166144 × 24 | 7974912 |

The payload is 250.98 MiB, down from 486.75 MiB with FP8. Both the target
and the causal DFlash2 draft use this one table. The two lookup modes are

- **Resident** loads the packed tensors on the GPU and unpacks selected rows
  directly into the FP16 output on CUDA.
- **On demand** maps the sidecar read-only for the life of the single-model
  CLI. The CPU reads back token IDs, unpacks their rows, and transfers the
  FP16 result to the GPU. This avoids a full device table allocation.
  File cache still consumes shared RAM. Each lookup synchronizes the stream.
  Use text only, disable graph capture and keep the file immutable until exit.
  Do not combine either INT4 mode with `--offload-embedding`.

## Reproduce the standalone check

Use the pinned [separate build](README.md#build-in-a-separate-checkout)
with its loader patch. From this directory, **before configuring CMake**,
apply the additional native changes to that same disposable checkout.
The original Edge-LLM code is covered by the [Apache license](LICENSE-Edge-LLM).

```bash
git -C "$EDGE_COPY" apply --check "$PWD/embedding-int4.patch"
git -C "$EDGE_COPY" apply "$PWD/embedding-int4.patch"
```

Finish the build. From the parent directory, use the Edge-LLM Python
environment and the [original standalone outputs](../README.md#reproduce-the-standalone-check).
These commands test the packing, create a separate bundle and exercise
on-demand lookup. Check free memory and use an idle device with a memory
watchdog. Leave the demand variable unset for the resident control and
write to a fresh output path.

```bash
set -eu
python3 test_port.py
free -h
python3 embedding_int4.py "$OUT/int4" "$OUT/build1" "$OUT/standalone4"
free -h
EDGELLM_PLUGIN_PATH="$BUILD/lib/libNvInfer_edgellm_plugin.so" \
EDGELLM_READONLY_CHECKPOINT=1 EDGELLM_SHARE_NANBEIGE_HEAD=1 \
EDGELLM_DISABLE_CUDA_GRAPH=1 CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 \
EDGELLM_NANBEIGE_DEMAND=1 "$BUILD/bin/llm_inference" \
  --engine-dir "$OUT/standalone4" --checkpoint-dir "$OUT/int4" \
  --input-file "$PWD/smoke.json" --output-file "$OUT/demand4.json"
```

For a paired bundle the exporter takes the original `buildspec` directory
in place of `build1` and a new destination. The experimental run used the
[paired build](../README.md#paired-build-only), 512 FP16 KV positions,
a 256-token input limit, batch one and `--spec-decode` with the converted
draft checkpoint. Both loader options were active. Only use a device with
sufficient headroom for paired testing.

## Checks and limitations

On JetPack 7.2, L4T R39.2.2, TensorRT 11.4.1.31 and MAXN_SUPER we linked
an isolated CLI against the existing SM87 build and regenerated its CUDA
device link. The clean CMake procedure is an alternative. We checked all
510,394,368 values against the FP16 source with a tolerance of 0.501 times
each group's scale. Relative L2 error was 0.118 before FP16 output rounding.

Both standalone INT4 modes matched the 16 greedy tokens of the original
FP16 embedding control. Their top-ten log probability lists also agreed
with each other. This small check cannot establish general quality.

With DFlash2 the resident table crossed the 1,000 MiB free swap guard on
the first request. On-demand lookup completed both eight-token requests
from `smoke.json` with `num_logprobs` removed for both engines. The first
reply matched. On the second, the third token differed even in isolation.
The standalone target's top two candidates there were only 0.031 log
probability units apart. A [follow-up check](GREEDY.md) found an exact tie
in the verifier and a separate mismatch at step eight. An earlier two-request
attempt crossed the guard during shutdown. These checks establish that
the pair can execute, with correctness and memory stability still open.
