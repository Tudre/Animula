# llm-decode — LLM latency and decode speed

Measures the LLM stage on its own, through `llama-server`'s OpenAI-compatible
API, the way the pipeline calls it: one request at a time, a fixed spoken-style
system prompt, temperature 0, streamed output. Method: `docs/methodology.md`.

| File | What it does |
|---|---|
| `serve.sh` | Starts `llama-server` in Docker for one named configuration; `serve.sh stop` removes it. |
| `run.py` | Sends `prompts.txt` (24 prompts) once each and writes a JSONL event stream. No arithmetic. |
| `analyze.py` | Reads JSONL, drops the first turn, writes one CSV row per run with p50/p90/p99. |
| `prompts.txt`, `system_prompt.txt` | The fixed prompt set and system prompt. |

## Original collector (protocol v1)

```bash
# 1. Start one configuration (model files under $MODELS_DIR, see below)
MODELS_DIR=~/models benchmarks/llm-decode/serve.sh nanbeige-q4

# 2. Collect events (raw logs stay out of git, in benchmarks/raw/)
python3 benchmarks/llm-decode/run.py --label nanbeige-q4 \
  --model "Nanbeige4.1-3B.Q4_K_M.gguf (Q4_K_M)" \
  --model-source "mradermacher/Nanbeige4.1-3B-GGUF" \
  --binary "<image digest>" --other-load "none" \
  --out benchmarks/raw/nanbeige-q4.jsonl

# 3. Stop the server to free memory, then analyse
benchmarks/llm-decode/serve.sh stop
python3 benchmarks/llm-decode/analyze.py benchmarks/raw/*.jsonl \
  --out benchmarks/results/YYYY-MM-DD-llm-decode-<desc>.csv
```

`analyze.py` needs `numpy`. For the December 19 runs, use the configuration
names below and copy the corresponding CSV fields into `--model`,
`--model-source`, `--binary` and `--server-args`. Record current load with
`--other-load` and use a separate JSONL file per configuration.

The Docker port is bound to loopback. Starting a second configuration while
the named container exists fails. Stop your own server before switching.

## What the columns mean

| Column | Measured by | Meaning |
|---|---|---|
| `ttft_ms_*` | client clock | Request sent → first streamed token (answer or reasoning). |
| `e2e_ms_*` | client clock | Request sent → response finished. |
| `decode_tok_s_*` | llama-server `timings` | Generation speed for the turn. |
| `prefill_tok_s_*` | llama-server `timings` | Prompt processing speed for the uncached part of the prompt (the system prompt is cached after the first turn). |
| `draft_acceptance` | llama-server `timings` | Accepted draft tokens / drafted tokens (speculative decoding only). |
| `peak_mem_used_mb` | `/proc/meminfo`, every 0.5 s | Max of MemTotal − MemAvailable over the run, whole system. |
| `peak_swap_used_mb` | `/proc/meminfo` | Max swap in use over the run, whole system. |
| `turns_hit_max_tokens` | finish reason | Turns cut off at `max_tokens` (256). |
| `turns_with_content` | streamed deltas | Turns with non-whitespace text in the content channel. |
| `turns_with_reasoning` | streamed deltas | Turns with nonempty `reasoning_content` or literal `<think>` or `</think>` tags in content. |

The two stream counts can overlap. They are blank for older runs without
these flags. They cannot detect unmarked reasoning or measure answer quality.

`power_mode` is read from `/var/lib/nvpmodel/status` and named from
`/etc/nvpmodel.conf`, because the benchmark runs without sudo.

## Configurations (`serve.sh`)

All use `-c 2048 -np 1 -ngl 999 -ub 128 -b 512 --jinja`: a 2,048-token context,
one request slot, every layer on the GPU, and small batches so the larger
models fit in 8 GB.

| Config | Model file | Source | License |
|---|---|---|---|
| `nemotron-q3` | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf` (4.22 GB) | `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` | OpenMDW-1.1 |
| `nemotron-q4` | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` (5.06 GB) | same | OpenMDW-1.1 |
| `nemotron-q3-dflash`, `nemotron-q4-dflash` | as above, plus draft model `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` (0.74 GB) | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` | OpenMDW-1.1 |
| `nanbeige-q4` | `Nanbeige4.1-3B.Q4_K_M.gguf` (2.44 GB) | `mradermacher/Nanbeige4.1-3B-GGUF` | Apache-2.0 |
| `nanbeige-q8` | `Nanbeige4.1-3B.Q8_0.gguf` (4.18 GB) | same | Apache-2.0 |
| `nanbeige43-q4` | `nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf` (2.79 GB) | [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f) | Apache-2.0 |
| `nanbeige43-q6` | `nanbeige/Nanbeige4.3-3B-Q6_K.gguf` (3.72 GB) | same | Apache-2.0 |
| `qwen35-q4` | `qwen3.5/Qwen3.5-4B-Q4_K_M.gguf` (2.74 GB) | [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | Apache-2.0 |

The DFlash configurations add `--spec-type draft-dflash --spec-draft-n-max 7`
with an 8-bit draft KV cache (`-ctkd q8_0 -ctvd q8_0`).

## Known caveats

- **Docker image and CUDA version.** `serve.sh` uses the ggml-org
  `server-cuda13` image (build b11459, pinned by digest). It is built on CUDA
  13.4, while JetPack 7.2 ships a CUDA 13.2 driver, so it needs
  `NVIDIA_DISABLE_REQUIRE=1` and relies on CUDA minor-version compatibility.
- **Thinking.** Requests ask for `enable_thinking: false`. Nanbeige4.1-3B does
  not honour this with its bundled chat template and reasons until
  `max_tokens`, so its TTFT counts reasoning tokens and its e2e time is not a
  usable answer latency. Its decode speed is still comparable.
- **Memory margin.** `nemotron-q3-dflash` peaks at about 7.35 GB of 7.48 GB
  with swap in use, and fails to load (`failed to allocate compute pp buffers`)
  if started less than a minute after another model was unloaded. Wait until
  `free -m` shows about 6 GB available before starting it.
  `nemotron-q4-dflash` does not fit at all (`failed to load draft model`).
- **Third-party quantizations.** The Unsloth and mradermacher files are
  community conversions, not the original publishers' releases.
- **Prompt caching (`llama-server`).** The system prompt must be byte-identical
  and come first in every request, otherwise prompt caching silently misses.
  Verify cache hits in verbose `llama-server` logs (see `docs/methodology.md` →
  Prefix-cache hygiene).

## Nanbeige4.3 with DFlash2 (protocol v2, component)

`dflash2.py` launches the pinned Linux ARM64 CUDA 13 server (b13499,
commit `79513e8fbb9d1d668b5d5f085789576aa077b061`) for one run. The old
b11459 server supports a different draft algorithm. The two controls and
the candidate use the same image, target weights, one slot, 2,048 context,
FP16 KV, Flash Attention on, 512 batch, 128 microbatch and full GPU offload.
Only the candidate adds the official [DFlash2 Q4_K_M draft](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/tree/45d094369a6b9a069431a3b2dd83dcb8bd4d32fc).
It proposes seven tokens alongside the anchor, matching the trained block
size of eight. Keep all three GGUF files in `$MODELS_DIR/nanbeige/`,
defaulting to `~/models/nanbeige/`. The exact revisions are in the CSV.

The default Q6 DFlash2 run timed out in a host prompt cache update and
made the device unresponsive for several minutes. The example uses the
follow-up Q6 configurations with `--cache-ram 0` to disable host prompt
snapshots. Active-slot prefix reuse still works. The follow-up added a low-swap guard
(less than 750 MiB free), now applied to all configurations. The original Q6 labels omit `-ram0`.

From this directory on an idle Orin Nano, pull the pinned image once,
then collect each triplet under a shared lock. The example checks available
memory before each launch and stops the sequence on error. Update the load
description to match the host. Use a fresh output directory on each repeat.

```bash
set -eu
docker pull ghcr.io/ggml-org/llama.cpp@sha256:48b1b70584dddab6823b23d9cb7c1dc6ecf4559ba44d30ae6fc623bf6009e4f3
out=../raw/nanbeige43-dflash2
mkdir -p "$out"
(
  flock -n 9
  for target in q4 q6-ram0; do
    for phase in before dflash2 after; do
      free -h
      label="$target-$phase"
      python3 dflash2.py "$label" --other-load "idle host" --out "$out/$label.jsonl"
    done
  done
) 9>/tmp/inference-hillclimb.lock
python3 analyze_dflash2.py "$out"/q{4,6-ram0}-{before,dflash2,after}.jsonl --out "$out/summary.csv"
```

The collector samples system memory, server PSS when readable, temperatures,
clock rates, OC events and power mode from before launch through shutdown
at nominal 0.5 s intervals. The throttle indicator
uses rising OC counters on this Jetson with overcurrent throttling enabled.
The duration of throttling is unknown. A 7,100 MiB guard aborts collection on memory
pressure. The runner requests graceful shutdown with SIGTERM. Memory peaks include startup and the
two post-run probes. Thermal and clock fields show minimum, maximum and final
readings (millidegrees Celsius, CPU kHz, GPU/EMC Hz). GPU allocation data
is blank if the driver does not expose residency. PSS overlaps system RAM.

- Cold turn 0 is reported separately. Warm percentiles use successful turns.
  The partial prefill rate covers only the uncached suffix. ICL is the time
  between content-bearing stream chunks. The server supplies token counts.
- Draft acceptance pools accepted and proposed tokens across counted turns.
  Greedy matches compare exact UTF-8 reply digests with the first plain run
  of that target. Digests stay local. Empty replies, reasoning, repeated
  spans and abnormal stops fail a turn. Three simple markers check for
  eight minutes, three teaspoons and Canberra on the relevant prompts.
  These checks do not grade overall answer quality.
- Separate synthetic retrieval requests place a six-digit code near the
  middle at half and near-full context. The CSV gives the actual prompt
  lengths and exact match flags. Neither probe contributes to latency
  percentiles. With 23 warm replies, p99 is descriptive.

### Quantized KV context test

Use the same b13499 image and Q4_K_M target and draft above. This separate
capacity test disables context shifting, automatic fitting and host snapshots.
`--kv` sets K and V for **both** models. Use one window at a time on an
idle host. Start small, check free memory and the previous run's headroom
before increasing the window. The sampler flags a stop below 512 MiB
available RAM or 850 MiB free swap on this device. A request already
processing a prompt can continue until the next response or timeout.

From this directory, this example checks memory, collects a 4,096-token
run under the shared lock and summarizes the local event file. Use a new
filename for every run and describe the actual background load.

```bash
set -eu
out=../raw/nanbeige43-context
mkdir -p "$out"
free -h
flock -n /tmp/inference-hillclimb.lock python3 dflash2.py q4-ram0-dflash2 \
  --window 4096 --kv q8_0 --seed 743 --other-load "idle host" \
  --out "$out/q8_0-4096-743.jsonl"
python3 analyze_dflash2.py "$out"/*.jsonl --out "$out/summary.csv"
```

`kv_context.py` uses the server's chat template and tokenizer to place
21 station identifiers throughout a synthetic document. It checks the
middle record in a separate half-window document, then queries the middle
of the full document with caching off. Cold TTFT measures this second
prefill on a loaded server. The next 20 requests reuse the document and
ask for the remaining records in a fixed permutation. Only these successful
warm requests contribute to percentiles. The half-window probe is untimed.

A pass requires all 22 exact answers after trimming whitespace, normal
stops, no detected reasoning, active DFlash2, stable power mode, GPU
activity and memory headroom. Full prompts must occupy at least 98% of
the window with room for 32 output tokens. Warm requests must reuse at
least 95% of the window. Keep the matching `.log` beside each `.jsonl`.
The analyzer checks both KV allocations, GPU offload and the absence of
truncation in the b13499 server log. Keep failed runs in the CSV and check
`capacity_check` before comparing timings. There is no latency cutoff
for a pass beyond request timeouts.

## Standalone TensorRT and llama.cpp Q4 (protocol v2, component)

Start with the [standalone port](../nanbeige-edge/README.md#reproduce-the-standalone-check)
through its reference check. Keep `OUT` pointing to the directory containing
`build1/` and `int4/`. Use the same Edge-LLM Python environment and plugin
path. The loopback wrapper supplies the prebuilt bundle to the v0.12.1
server in-process. It refuses speculative bundles. Stage the pinned b13499
image from the DFlash2 instructions above and the official
[Q4_K_M GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f)
in `$MODELS_DIR/nanbeige/` (default `~/models/nanbeige/`). No draft is used.

From this directory, run on an idle MAXN_SUPER device with port 8000 free.
The lock serializes GPU work. Check available memory before each load and
use a fresh results directory. The optional `--audit` argument takes a path
to the Jetson memory audit script for an extra loaded snapshot. Set the load
description to match the actual host.

```bash
set -eu
: "${OUT:?set OUT to the port directory}"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
results=../raw/nanbeige43-standalone
mkdir -p "$results"
(
  flock -n 9
  for name in q4-before edge q4-after edge-repeat q4-final; do
    trim=()
    case "$name" in
      edge-repeat) label=edge; trim=(--trim-client) ;;
      q4-final) label=q4-after; trim=(--trim-client) ;;
      *) label=$name ;;
    esac
    free -h
    python3 standalone.py "$label" "${trim[@]}" --port-dir "$OUT" --other-load "idle" \
      --out "$results/$name.jsonl"
  done
) 9>/tmp/inference-hillclimb.lock
python3 analyze_dflash2.py "$results"/{q4-before,edge,q4-after,edge-repeat,q4-final}.jsonl \
  --out "$results/summary.csv"
```

For the repeat and final control, `--trim-client` lets glibc return unused
client allocations after loading the tokenizer, before checking memory.
It leaves the server and the memory thresholds unchanged.

Both servers receive identical token IDs for the 24 non-thinking prompts
(79–92 input tokens), greedy decoding, a 256-token limit, one slot and
2,048 FP16 KV positions. Reuse is disabled on every request. The client
measures time to first nonempty text (TTFT), gaps between text chunks and
request time through stream completion. It re-tokenizes visible text with
one tokenizer and divides the visible token count minus one by the time
between first and last text chunks. This estimates delivered decode speed.
Chunk boundaries can differ from token boundaries. The earlier DFlash2
table uses server timings and prefix reuse. Separate prefill rates are
blank here because the servers lack a common prefill timer.

## Results

### 2026-12-19 — [Standalone Nanbeige4.3-3B on TensorRT and llama.cpp Q4](../results/2026-12-19-llm-decode-nanbeige43-standalone.csv)

**TensorRT delivered about 69% more visible tokens per second.** On
the Jetson Orin Nano 8 GB (JetPack 7.2, L4T R39.2.2, MAXN_SUPER), the
custom Edge-LLM v0.12.1 engine used round-to-nearest INT4 in groups
of 128. The llama.cpp b13499 control used Q4_K_M. Both allocated
352 MiB for a 44-layer FP16 cache. This comparison includes differences
in quantization, serving stack and runtime.

Each row shows medians over 23 requests to a warm server with an empty
prompt cache. Startup is wall time to the first successful health poll
(about one-second polling resolution). Turn zero is separate in the CSV.
The CSV also includes p90 and descriptive p99. RAM is the sampled peak
of system-wide `MemTotal − MemAvailable` at 0.5 s intervals. Per-process
GPU residency was unavailable.

| Run | Decode (tok/s) | TTFT (ms) | Full reply (s) | Startup (s) | Peak RAM (MiB) | Added swap (MiB) | OC3 increase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 first | 11.40 | 258.0 | 4.82 | 7.47 | 5,138 | 0.8 | 23 |
| TensorRT | 19.27 | 165.2 | 3.02 | 13.15 | 5,707 | 66.9 | 471 |
| Q4 middle | 11.41 | 258.0 | 4.82 | 6.24 | 5,164 | 0.2 | 19 |
| TensorRT repeat | 19.22 | 165.5 | 3.03 | 13.17 | 5,637 | 64.5 | 277 |
| Q4 final | 11.40 | 257.8 | 4.82 | 6.29 | 5,020 | 0.5 | 6 |

A roughly 2 h 21 min break preceded the middle control. The last three
runs form a closely spaced Q4 → TensorRT → Q4 comparison. One preflight
before the repeat refused to load the model due to insufficient headroom.
Releasing unused client allocations let the repeat and final control run
with the same memory limits.

All 120 streams stopped normally and reported zero cached tokens.
Each run passed the three factual marker checks. Each backend reproduced
its own 23 steady-state replies exactly, but only 1 of 23 matched across
backends. `greedy_matches` compares against the first Q4 run and
`repeat_matches` compares against the first run of the same backend.
TensorRT finished sooner on all 23 counted prompts in each comparison
with adjacent controls. Median visible output length was 55 tokens for
TensorRT and 52 for Q4 (means of 49.9 and 55.7 respectively).
Reply length and content affect completion time. These checks leave
general answer quality and fidelity to BF16 open.

The faster deployment took longer to load, used more shared memory and
registered more OC3 overcurrent events. Counters give no throttle
duration or energy measurement. These short, single-request tests leave
long-context behavior and voice pipeline residency untested.

### 2026-12-19 — [Nanbeige4.3-3B Q4_K_M + DFlash2 context](../results/2026-12-19-llm-decode-nanbeige43-context.csv)

**23,552 tokens** was the largest window to pass the synthetic test twice
on an idle Orin Nano 8 GB, JetPack 7.2, L4T R39.2.2, `MAXN_SUPER`. Both
loads used `q4_0` for target and draft K and V. The combined KV buffers
occupied 1,267.88 MiB. Both runs passed the 11,733-token probe and all
21 lookups at 23,509 tokens, including 20 with 23,496 cached tokens.
The remaining 43 slots include the 32-token reply budget.

Rows follow execution order. Cold time is one uncached TTFT. Warm values
are medians of 20 correct lookups per passing run. The exact count covers
the near-full document only. Seed 744 used a fresh server and document.

| Window | KV | Seed | Exact | Cold (s) | Warm TTFT (ms) | Warm tok/s | Min available RAM / free swap (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | q8_0 | 743 | 21/21 | 12.2 | 156 | 59.76 | 1,440 / 1,413 |
| 8,192 | q8_0 | 743 | 21/21 | 27.7 | 217 | 50.59 | 1,294 / 1,309 |
| 16,384 | q4_0 | 743 | 21/21 | 72.5 | 383 | 28.61 | 1,267 / 1,299 |
| 16,384 | q5_1 | 743 | 20/21 | 73.1 | — | — | 1,183 / 1,023 |
| 24,576 | q4_0 | 743 | 20/21 | 134.4 | — | — | 1,112 / 971 |
| 26,624 | q4_0 | 743 | timeout | — | — | — | 1,140 / 1,098 |
| 23,552 | q4_0 | 743 | 21/21 | 123.9 | 512 | 22.50 | 1,176 / 1,011 |
| 23,552 | q4_0 | 744 | 21/21 | 129.8 | 514 | 22.48 | 1,177 / 1,018 |

The two 20/21 runs missed the second record in document order. Each
finished without truncation. At 26,624 the server allocated 1,433.25 MiB
of KV, took 63.5 seconds to become ready and processed just 3,584 tokens
in 87 seconds before the half-window request timed out at 90 seconds.
No full prompt ran there. We skipped 32,768 given that slowdown and its
estimated 1,764 MiB KV cost. Untested lengths and other inputs may behave
differently. The GGUF's 524,288-token training context is separate from
this device result.

At 23,552, copying short identifiers yielded 98.6–99.6% draft acceptance.
Do not extrapolate that decode rate to conversational answers. Both runs
registered OC3 events (2,852 and 2,684 respectively), with unknown throttle
duration. This test excludes other voice components and makes no claim
about long-form reasoning or sustained operation.

### 2026-12-19 — [DFlash2 component benchmark, protocol v2](../results/2026-12-19-llm-decode-nanbeige43-dflash2.csv)

JetPack 7.2, L4T R39.2.2, MAXN_SUPER. Each row compares a fresh plain run,
DFlash2, and a second plain run on b13499. All 216 timed requests stopped
normally with nonempty content, no detected reasoning or loops, and all
three factual markers per run. Each median below uses 23 warm turns.
Every warm request partially reused the prefix. Match counts compare
DFlash2 with the first control. Both controls in each group matched 23/23.

| Target and host cache | Decode before / draft / after (tok/s) | First token (ms) | Full reply (s) | Draft accepted | Replies matched |
|---|---:|---:|---:|---:|---:|
| Q4 default | 11.39 / 22.79 / 11.40 | 143 / 146 / 140 | 4.71 / 2.46 / 4.69 | 599/4,088 | 15/23 |
| Q6 default, failed retrieval | 10.12 / 17.02 / 10.12 | 168 / 222 / 168 | 6.19 / 3.68 / 6.18 | 703/4,396 | 11/23 |
| Q6 host cache off | 10.12 / 17.83 / 10.12 | 135 / 140 / 135 | 6.16 / 2.83 / 6.15 | 702/4,445 | 10/23 |

- Q4 emitted about 2.03 tokens per verification including the anchor.
  It finished sooner on all 23 prompts. Even among the 15 identical replies,
  median completion fell from 4.38 to 2.46 seconds. The differing replies
  prevent a claim of greedy equivalence. These checks cannot determine
  whether different wording changed quality.
- Default Q6 with the draft completed the timed turns and 1,012-token
  probe, then timed out waiting for the near-full probe. The server logged
  a 414 s prompt-cache update. Docker inspection also timed out. A direct
  SIGTERM to the verified server led to exit 0. Telemetry ended before
  final cleanup, so peaks are observed lower bounds. The second plain
  control ran after recovery. The separate Q6 triplet without host prompt
  snapshots passed both probes on all three runs. Peak swap in the draft
  run fell from 1,571 to 990 MiB. One pass cannot establish long-term stability.
- All runs recorded OC3 events with throttling enabled. The
  [Jetson power guide](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)
  identifies OC3 as instantaneous overcurrent. Q4 registered 27 / 5,309 / 45
  events over the three sampled intervals. These counts do not establish
  throttle duration. No clocks or power limits were changed.
- These results apply to the LLM alone. The earlier b11459 comparison below
  used protocol v1 and a different runtime. It is not a DFlash2 control.

### 2026-12-19 — [Nanbeige4.3-3B and Qwen3.5-4B](../results/2026-12-19-llm-decode-nanbeige43-vs-qwen35.csv)

JetPack 7.2, L4T R39.2.2, `MAXN_SUPER`. One run each, in order
`nanbeige43-q4`, `qwen35-q4`, `nanbeige43-q6`. Each used the common flags
plus `-lv 4` to verify GPU offload and prefix reuse. The first request was
dropped. All 23 remaining requests per model reused cached tokens, returned
content and stopped normally. None emitted detected reasoning with
`enable_thinking: false`.

| Config | TTFT p50 / p90 (ms) | Decode p50 (tok/s) | Mean tokens | Full reply p50 / p90 (s) | Peak RAM / swap (MiB) |
|---|---:|---:|---:|---:|---:|
| `qwen35-q4` | 232 / 365 | 15.38 | 35.3 | 2.60 / 3.58 | 5,934 / 602 |
| `nanbeige43-q4` | 179 / 194 | 10.86 | 53.0 | 5.53 / 6.56 | 5,284 / 519 |
| `nanbeige43-q6` | 179 / 198 | 8.87 | 54.3 | 6.05 / 8.05 | 6,138 / 579 |

Both Nanbeige builds started sooner and finished later than Qwen. They
generated more tokens on average and decoded more slowly. Token counts
depend on the tokenizer. The [4.3 configuration](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/main/config.json)
specifies two passes through 22 shared layers. The server reported 44
transformer layers. This test does not isolate the cost of looping.

The CSV includes p99, which is sensitive to a single long reply at this
sample size. Peak memory includes other processes and the warm-up turn.
Time to first audio and answer quality were outside this test.

### 2026-12-03 — `results/2026-12-03-llm-decode-nemotron-nanbeige-dflash.csv`

L4T R39.2.2, `MAXN_SUPER`, 23 counted turns per run (first of 24 dropped).
Other load: idle agent processes only.

| Config | TTFT p50 / p90 (ms) | Decode p50 / p90 (tok/s) | e2e p50 (ms) | Mean tokens | Peak mem / swap (MB) |
|---|---|---|---|---|---|
| `nemotron-q3` | 225 / 232 | 15.4 / 15.6 | 1,653 | 23.4 | 6,663 / 836 |
| `nemotron-q3-dflash` | 233 / 243 | 17.3 / 23.0 | 1,507 | 23.7 | 7,355 / 1,187 |
| `nemotron-q4` | 233 / 250 | 13.4 / 13.5 | 1,890 | 23.9 | 7,204 / 1,090 |
| `nemotron-q4-dflash` | did not load (out of memory) | | | | |
| `nanbeige-q4` | 197 / 204 | 19.3 / 19.3 | 13,329 * | 256 * | 4,585 / 931 |
| `nanbeige-q8` | 226 / 231 | 15.9 / 15.9 | 16,111 * | 256 * | 6,163 / 914 |

\* Every Nanbeige turn hit `max_tokens` while reasoning (see caveats), so its
e2e time is not an answer latency.

DFlash draft acceptance was 17.7% on these short (about 24-token) spoken
answers. Peak memory is whole-system and includes about 1 GB used by other
processes.
