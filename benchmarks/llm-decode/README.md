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

## Running it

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

## Results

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
