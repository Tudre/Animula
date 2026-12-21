# Nanbeige4.3-3B on TensorRT Edge-LLM

**Exploratory port, 2026-12-19.** The standalone INT4 target built and
generated tokens on an Orin Nano 8 GB. The DFlash2 pair later completed a short
[on-demand INT4 embedding check](lowmem/INT4.md) with a greedy output
mismatch and very little swap headroom. **Avoid running the pair on an 8 GB
device.** A load stalled the host for about 91 minutes despite a memory
watchdog. No production defaults or benchmark baselines change here.

The [context screen](context/README.md) tests fresh retrieval with the INT4 pair.

See the [initialization memory investigation](INITIALIZATION.md) for
reader-only diagnostics that do not require loading either engine.

The [optional native loader patch](lowmem/README.md) adds read-only
checkpoint registration and output-head sharing, with a bounded test.

## What the adapter does

- `convert.py` reads the official BF16 files in chunks. It rounds each group
  of 128 input channels to symmetric INT4, including the LM head, and
  stores it in GPTQ layout. The quantizer uses round-to-nearest without
  calibration. It differs from the official mixed INT4/INT8 release and
  llama.cpp Q4_K_M. Embeddings and normalization weights stay in FP16.
- `build.py` registers a process-local model family using the v0.12.1
  builder's private registry. It applies the same 22 decoder blocks twice,
  normalizes after each pass and supplies 44 separate KV inputs and
  outputs. Checkpoint bindings are shared by weight name. No changes
  to the installed Edge-LLM tree are required by the target adapter.
- `reference.py` independently unpacks the converted model and computes
  full causal attention in NumPy FP32. It feeds back the actual greedy
  prefix to compare every cached decode step to a forward pass without
  KV reuse. This tests execution of the converted weights. It does not
  measure loss from quantization against BF16.

## Reproduce the standalone check

Tested with JetPack 7.2, L4T R39.2.2, CUDA 13.2, TensorRT 11.4.1.31,
`MAXN_SUPER`, and [Edge-LLM v0.12.1](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/23aa9e4da4a549f15cf0357e0ab1b1d26071132e)
built for SM87. Use the Edge-LLM Python environment with NumPy and
`tokenizers`, the matching plugin and C++ executable. Set `EDGE` to the
source checkout and `OUT` to a new absolute directory outside Git.
Run each stage separately on an idle device. Check available RAM and
swap before each load. Keep the model directories in place for inference.

From this directory, fetch only data files from the pinned target,
run the offline tests and convert the two BF16 shards.

```bash
set -eu
: "${EDGE:?set EDGE}" "${OUT:?set OUT}"
mkdir -p "$OUT"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$EDGE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hf download Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 \
  --include '*.json' --include '*.safetensors' --local-dir "$OUT/target"
python3 test_port.py
free -h
python3 convert.py "$OUT/target" "$OUT/int4"
```

Build the one-slot engine with a 512-token input profile and 2,048 KV
slots. The engine needs the external checkpoint at runtime.

```bash
free -h
python3 build.py --model-dir "$OUT/int4" --engine-dir "$OUT/build1" \
  --components llm --max-batch-size 1 --max-input-len 512 \
  --max-kv-cache-capacity 2048 --plugin-path "$EDGE/build/lib/libNvInfer_edgellm_plugin.so"
```

Use the two raw synthetic completions in `smoke.json` to capture eight
greedy steps each, then compare token IDs from the saved file on the CPU.
Keep this raw file local.

```bash
free -h
"$EDGE/build/bin/llm_inference" --engine-dir "$OUT/build1" --checkpoint-dir "$OUT/int4" \
  --input-file "$PWD/smoke.json" --output-file "$OUT/run1.json"
free -h
python3 reference.py "$OUT/int4" "$OUT/run1.json"
```

All 16 top choices agreed. Fifteen steps shared all ten top candidates
and the other shared nine. The script requires the same top choice and
at least eight common candidates per step. This tiny raw-completion
check leaves conversational quality and long context open. See the
[standalone serving comparison](../llm-decode/README.md#standalone-tensorrt-and-llamacpp-q4-protocol-v2-component)
for measured latency and memory against llama.cpp Q4_K_M.

## Paired build only

The [official draft](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2/tree/0cf2149218bd5ea806c0e7c0760b146b036bd2c4)
omits the causal flag. The conversion assumes causal proposal attention,
copies block size 8 into `dflash_config`, and retains taps 1, 10, 22, 32
and 40. It preserves the target-state projection, codebooks, selector
projection, convolution base kernels and norms in FP16. The following
builds the two graphs and optionally creates an alternative copy with
an FP8 embedding sidecar. The sidecar changes the input precision.
Neither the FP16 nor the FP8 embedding pair has passed a generation check.

```bash
hf download Nanbeige/Nanbeige4.3-3B-Dflash2 --revision 0cf2149218bd5ea806c0e7c0760b146b036bd2c4 \
  --include '*.json' --include '*.safetensors' --local-dir "$OUT/draft"
free -h
python3 convert.py "$OUT/draft" "$OUT/draft4"
free -h
python3 build.py --model-dir "$OUT/int4" --engine-dir "$OUT/buildspec" \
  --components llm --max-batch-size 1 --max-input-len 256 --max-kv-cache-capacity 512 \
  --plugin-path "$EDGE/build/lib/libNvInfer_edgellm_plugin.so" \
  --spec-type dflash --draft-model-dir "$OUT/draft4"
python3 embedding.py "$OUT/int4" "$OUT/buildspec" "$OUT/paired8"
```
