#!/bin/bash
# Build two isolated diagnostics. Neither links the inference application.
set -eu
: "${EDGE:?set EDGE to the Edge-LLM v0.12.1 checkout}"
: "${PROBE_OUT:?set PROBE_OUT to a new directory}"
cd "$(dirname "$0")"
test "$(git -C "$EDGE" rev-parse HEAD)" = 23aa9e4da4a549f15cf0357e0ab1b1d26071132e
git -C "$EDGE" diff --quiet HEAD -- cpp/runtime/weight/checkpointReader.cpp
mkdir "$PROBE_OUT"
reader="$EDGE/cpp/runtime/weight/checkpointReader.cpp"
sed -e 's/Mode::kCopyOnWrite/Mode::kReadOnly/g' \
    -e 's/cudaHostRegisterMapped)/cudaHostRegisterMapped | cudaHostRegisterReadOnly)/g' \
    "$reader" > "$PROBE_OUT/readonly.cpp"
test "$(grep -c 'cudaHostRegisterReadOnly' "$PROBE_OUT/readonly.cpp")" = 2
for variant in stock readonly; do
    src="$reader"
    if test "$variant" = readonly; then src="$PROBE_OUT/readonly.cpp"; fi
    g++ -std=c++17 -O1 -Wno-deprecated-declarations -I"$EDGE/cpp" -I"$EDGE/build/include" \
        -I"$EDGE/3rdParty/nlohmannJson/include" -I/usr/local/cuda/include \
        reader_probe.cpp "$src" -L"$EDGE/build/lib" -ledgellmCore \
        -L/usr/local/cuda/lib64 -lcudart -lnvinfer -o "$PROBE_OUT/$variant"
done
