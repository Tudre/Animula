# Optional low-memory loader for Nanbeige4.3

This patch targets [TensorRT Edge-LLM v0.12.1](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/23aa9e4da4a549f15cf0357e0ab1b1d26071132e).
It changes the native loader and requires rebuilding its C++ consumers.
Keep the stock installation separate. The upstream code in the patch is
copyright NVIDIA Corporation & Affiliates under the [Apache License 2.0](LICENSE-Edge-LLM).

## Controls

Both switches default to off. Set either or both to `1` in the environment
of the new executable. Keep the checkpoint files immutable throughout
initialization, including when using symlinks.

- `EDGELLM_READONLY_CHECKPOINT` selects a read-only mapping and
  `cudaHostRegisterReadOnly` on supported Linux devices. The choice stays
  with the shard for both whole-binding and windowed reads. Unsupported
  devices keep the original copy-on-write path. Registration errors still
  propagate. File-backed pages remain resident during a read.
- `EDGELLM_SHARE_NANBEIGE_HEAD` lets a single-device DFlash2 draft borrow
  the validated Nanbeige target's packed output weights and scales.
  This saves a second transform and allocation for those two bindings.
  It retains the base allocation via shared ownership. The target already
  stays resident during speculation. The draft continues to own its other
  tensors and undergo normal checkpoint and engine validation.

The planner compares the actual checkpoint directory, CUDA device and
both complete binding recipes after removing the source selector.
A different transform, unsupported recipe, refit, storage alias, or
missing head input leaves the ordinary independent allocation in place.
Errors in checkpoint validation remain fatal. Both native initialization
paths pass the base manager to the draft.

## Build in a separate checkout

Use an **unmodified, disposable** checkout at the pinned revision, with
its submodules and SM87 CuTe DSL artifacts prepared per NVIDIA's build
instructions. Set `EDGE_COPY` to that checkout, `BUILD` to a new build
directory, and `OUT` to the [port](../README.md) outputs. Use absolute
paths. From this directory the following applies the patch, adds a local
test target and builds the CLI and test for JetPack 7.2.

```bash
set -eu
: "${EDGE_COPY:?}" "${BUILD:?}" "${OUT:?}"
test "$(git -C "$EDGE_COPY" rev-parse HEAD)" = 23aa9e4da4a549f15cf0357e0ab1b1d26071132e
test -z "$(git -C "$EDGE_COPY" status --porcelain)"
git -C "$EDGE_COPY" apply --check "$PWD/edge-llm-v0.12.1.patch"
git -C "$EDGE_COPY" apply "$PWD/edge-llm-v0.12.1.patch"
cp test_lowmem.cpp "$EDGE_COPY/examples/cpp/"
cat >> "$EDGE_COPY/examples/cpp/CMakeLists.txt" <<'CMAKE'

edgellm_add_cpp_application(test_lowmem TensorRTEdgeLLM::Core edgellmApplicationSupport)
set_target_properties(test_lowmem PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
CMAKE
export LIBRARY_PATH="/usr/local/cuda/targets/sbsa-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
cmake -S "$EDGE_COPY" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTRT_PACKAGE_DIR=/usr -DEMBEDDED_TARGET=jetson-orin -DCUDA_CTK_VERSION=13.2 \
  -DCMAKE_TOOLCHAIN_FILE="$EDGE_COPY/cmake/aarch64_linux_toolchain.cmake"
cmake --build "$BUILD" --parallel 2 --target test_lowmem llm_inference NvInfer_edgellm_plugin
```

## Verify without loading the paired engines

Use an idle GPU with sufficient shared RAM and swap. The test reads
`paired8/` configuration metadata and the converted `int4/` and `draft4/`
checkpoints. It instantiates the target's two output bindings and a draft
reference, then compares all 116 transformed draft inputs, including the
FP16 to FP32 projection. It checks both shared addresses after moves,
destroys the target manager before the final byte comparison, and exercises
the opt-out and a deliberate recipe mismatch. Temporary metadata contains
local paths and checkpoint samples. Keep it outside Git.

```bash
export LD_LIBRARY_PATH="/opt/nvidia/l4t-gpu-libs/nvgpu:/usr/local/cuda/lib64:$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
(
  flock -n 9
  free -h
  "$BUILD/bin/test_lowmem" "$OUT" "$OUT/new-lowmem-test"
) 9>/tmp/inference-hillclimb.lock
```

The test uses a metadata-backed model view. It does not deserialize either
engine or exercise draft verification. For a standalone regression check,
run the [target smoke test](../README.md#reproduce-the-standalone-check)
with the new binary, a fresh output file and both switches enabled.
Set `EDGELLM_PLUGIN_PATH` to `$BUILD/lib/libNvInfer_edgellm_plugin.so`
if using a nonstandard directory layout. Only
the mapping optimization applies to a standalone target. Do not load
the paired engines on an 8 GB board after the [earlier stall](../INITIALIZATION.md).

## Exploratory verification on 2026-12-20

On Orin Nano 8 GB, JetPack 7.2, TensorRT 11.4.1.31, MAXN_SUPER,
the isolated CLI and test were linked after recompiling the 69 affected
native translation units against the existing SM87 build. The fresh
CMake recipe above is an alternative for a clean tree.

- All 834,738,688 bytes across 116 transformed inputs matched. The
  draft's own allocation went from 834,738,688 to 571,566,592 bytes.
  The manager reported 263,172,096 bytes shared. Both negative cases
  retained independent addresses.
- The [mapping probe](../reader_probe.cpp) linked to this patched reader
  saw 251,168 KiB of anonymous checkpoint pages for each head read and
  92,164 KiB for the draft projection with the switch off. With it on,
  both measurements were zero. All source bytes matched. File-backed
  pages still occupy RAM. The temporary and persistent differences
  cannot be added to predict peak system memory.
- With both switches enabled, the standalone target produced the same
  16 greedy tokens and all 16 top-ten log probability lists matched
  the earlier unmodified CLI run. A subsequent [INT4 embedding experiment](INT4.md)
  reached generation with DFlash2 but failed greedy equivalence.
