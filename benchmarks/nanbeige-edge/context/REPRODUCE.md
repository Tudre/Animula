# Reproducing the component screen

Use an isolated board with ample memory. An earlier paired load stalled
an 8 GB host for 91 minutes. A polling guard cannot guarantee recovery.

Start with the [pinned target and draft](../README.md) and
[INT4 loader build](../lowmem/INT4.md). In the disposable Edge checkout
apply [trim.patch](trim.patch) before configuring CMake. This glibc CLI
calls malloc_trim(0) just before the request loop and saves partial
responses for diagnostics. The [upstream license](../lowmem/LICENSE-Edge-LLM)
applies. Copy count.cpp into examples/cpp alongside llm_inference.cpp and
add the following to examples/cpp/CMakeLists.txt to build a native ID probe.

```cmake
edgellm_add_cpp_application(count TensorRTEdgeLLM::Core edgellmApplicationSupport)
set_target_properties(count PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
```

Build count alongside llm_inference and copy the count binary to a fresh
scratch directory. Set PORT to the absolute nanbeige-edge directory,
OUT to the converted checkpoints root, and BUILD to the patched build.
Use the Edge Python environment. The following builds the 768-slot profile
and prepares the first workload. Check free memory before model operations.
Repeat with fresh paths for other sizes. Use max input equal to slots minus 40 except
for the 1,024-slot build, which used max input 1,024.

```bash
set -eu
export EDGELLM_PLUGIN_PATH="$BUILD/lib/libNvInfer_edgellm_plugin.so"
free -h
python3 "$PORT/build.py" --model-dir "$OUT/int4" --engine-dir build768 \
  --components llm --max-batch-size 1 --max-input-len 728 --max-kv-cache-capacity 768 \
  --plugin-path "$EDGELLM_PLUGIN_PATH" --spec-type dflash --draft-model-dir "$OUT/draft4"
free -h
python3 "$PORT/embedding_int4.py" "$OUT/int4" build768 paired768
python3 "$PORT/context/align.py" paired768 aligned768
python3 "$PORT/context/workload.py" paired768/tokenizer.json aligned768 q728 728 743
```

The benchmark reused the same immutable packed table across builds.
Only the disposable tokenizer copy changes. Edge inserts extra spaces
after special tokens with Metaspace first. With never it drops isolated
newlines, so the generator encodes the two role separators using the
newline byte token. This workaround only covers these pre-rendered chats.
Every native token must match the untouched Hugging Face tokenizer on
the original string. For a repeat use r728 and seed 744 in a fresh process.

Run under local GPU exclusion and the memory guard described in the
[results](README.md). Capture merged output in q728.log. Start hints.py
with arguments "$OUT" aligned768 q728.log after creating that file and
before loading. It advises eviction of read checkpoint pages after each
loader report and of the selector after decoder initialization. It leaves
the embedding alone. The CLI invocation inside the guard is

```bash
free -h
EDGELLM_NANBEIGE_DEMAND=1 EDGELLM_READONLY_CHECKPOINT=1 \
EDGELLM_SHARE_NANBEIGE_HEAD=1 EDGELLM_DISABLE_CUDA_GRAPH=1 \
CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 "$BUILD/bin/llm_inference" \
  --engine-dir "$PWD/aligned768" --checkpoint-dir "$OUT/int4" \
  --draft-checkpoint-dir "$OUT/draft4" --spec-decode --input-file q728.in.json \
  --output-file q728.json --dump-profile --profile-output-file q728.prof.json
python3 "$PORT/context/score.py" q728
```

score.py checks the native profile and retrieval. Check process exit,
telemetry, loader aliases and budget warnings separately. report.py takes
an output CSV and run stems for this board's guard logs. It rejects
partial runs after the first response for manual review. Keep all raw
requests, answers, logs and profiles outside version control.
