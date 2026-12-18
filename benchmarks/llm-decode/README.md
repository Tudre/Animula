# llm-decode — LLM latency and decode speed

Measures the LLM stage on its own, through `llama-server`'s OpenAI-compatible
API, the way the pipeline calls it: one request at a time, a fixed spoken-style
system prompt, temperature 0 by default, streamed output. Method:
`docs/methodology.md`.

**Collector protocol: `protocol_version: 2`.** `run.py` emits the v2 event
stream described below. Earlier results (for example 2026-12-03) were collected with
v1 and are grandfathered; their v2-only fields were not measured and are not
backfilled.

| File | What it does |
|---|---|
| `serve.sh` | Starts `llama-server` in Docker for one named configuration. `serve.sh preflight` checks the host read-only; `serve.sh stop` tears the container down gracefully. |
| `run.py` | Sends `prompts.txt` (24 prompts) once each and writes a `protocol_version: 2` JSONL event stream. No latency arithmetic, and no prompt or response text. |
| `analyze.py` | Reads JSONL, drops the first turn, writes one CSV row per run with p50/p90/p99. |
| `prompts.txt`, `system_prompt.txt` | The fixed prompt set and system prompt. |

## Running it

```bash
# 0. Pre-flight (read-only, no sudo): available memory, power mode, container ownership
benchmarks/llm-decode/serve.sh preflight

# 1. Collect events (raw logs stay out of git, in benchmarks/raw/).
#    --pre-launch-cmd starts the server *after* telemetry sampling has begun,
#    so pre-load memory, startup peaks and load-time OOMs are captured.
MODELS_DIR=~/models python3 benchmarks/llm-decode/run.py --label nanbeige-q4 \
  --model "Nanbeige4.1-3B.Q4_K_M.gguf (Q4_K_M)" \
  --model-source "mradermacher/Nanbeige4.1-3B-GGUF" \
  --binary "<image digest>" --other-load "none" \
  --pre-launch-cmd "benchmarks/llm-decode/serve.sh nanbeige-q4" \
  --out benchmarks/raw/nanbeige-q4.jsonl

# 2. Stop the server gracefully to free memory, then analyse
benchmarks/llm-decode/serve.sh stop
python3 benchmarks/llm-decode/analyze.py benchmarks/raw/*.jsonl \
  --out benchmarks/results/YYYY-MM-DD-llm-decode-<desc>.csv
```

If you start the server yourself instead of using `--pre-launch-cmd`, run
`serve.sh preflight` first, note its `start_mem_avail_mib`, and pass it as
`--start-mem-avail-mib`; otherwise `run.py` reads `MemAvailable` after the model
is already resident and `start_mem_source` is `run_start`, which is not a clean
pre-load figure.

`analyze.py` needs `numpy`.

### `run.py` options

| Flag | Default | Meaning |
|---|---|---|
| `--scope` | `component` | `component`, `harness` or `end-to-end` (recorded in `run_start`). This benchmark isolates the LLM, so use `component`. |
| `--temperature` | `0` | Sampling temperature. Non-zero values should be paired with `--seed`; `run.py` warns (`nonzero_temperature_without_seed`) if not. |
| `--seed` | none | Sampling seed, sent to the server and recorded. |
| `--sample-interval` | `0.5` | Telemetry interval in seconds. Each sample reads `smaps_rollup` for every readable process, so very small values add load. |
| `--start-mem-avail-mib` | `/proc/meminfo` at run start | Clean `MemAvailable` (MiB) measured before the server was launched. |
| `--pre-launch-cmd` | none | Command (no shell) that launches the server, run after the sampler starts. Its outcome is recorded as `server_launch_start` / `server_launch_done` / `server_launch_failed`. |
| `--pre-launch-timeout` | `900` | Seconds before `--pre-launch-cmd` counts as failed. |
| `--turn-timeout` | `600` | Per-turn timeout in seconds. |
| `--endpoint` | `http://127.0.0.1:8000` | Server address. `serve.sh` publishes the port on loopback only. |

Exit code: `0` completed, `2` partial, `1` failed, `130` aborted.

### Event stream (`protocol_version: 2`)

| Event | Contents |
|---|---|
| `run_start` | `protocol_version`, `date`, `scope`, `l4t`, `power_mode`, `label`, `model`, `model_source`, `binary`, `server_args`, `other_load`, `loadavg`, `temperature`, `seed`, `sampling` (`temp=0` or `temp=<t>, seed=<s>`), `max_tokens`, `n_prompts`, `sample_interval_s`, `start_mem_avail_mib`, `start_mem_source` (`pre_launch` if `--start-mem-avail-mib` or `--pre-launch-cmd` was given, else `run_start`). |
| `telemetry` | Every sample interval, from before the server launches until run end: `mem_total_kb`, `mem_available_kb`, `swap_total_kb`, `swap_free_kb`, `thermals_c` (named thermal zones), `clocks_khz` (readable CPU/GPU/EMC nodes), `throttle_observed`, `throttle_source`, `gpu_source`, `gpu_used_mib`, `top_pss_mib`, `pss_note`. |
| `request_sent`, `first_token`, `chunk_received` | Per-turn timestamps. `chunk_received` fires for every non-empty streamed delta and gives inter-chunk latency (`ICL`). |
| `turn_done` | Always emitted for every attempted turn, including timeouts and HTTP, connection and JSON errors: `status`, `failure_reason`, `finish_reason`, `timings`, `usage`, `prefix_cache_state`, `output_sanity`. |
| `turn_not_attempted` | A planned turn that never started (pre-launch failure or abort). |
| `run_end` | `run_status`, `power_mode_end`, `warnings`, turn counts, `failure_counts_by_reason`. |

Prompt and response text is never written. Output-sanity checks (the repeated
n-gram loop detector) run in memory only.

Telemetry values that cannot be read are `null` or omitted, never `0`:

- `thermals_c` and `clocks_khz` list only the sysfs nodes readable without sudo.
- `throttle_observed` is `true`, `false` or `"unknown"`, with `throttle_source`
  naming the sysfs evidence. Unreadable counts as `"unknown"`, not `false`.
- `gpu_source` is `nvmap:iovmm-clients`, `nvidia-smi:compute-apps` or `none`.
  On a stock install the NvMap debugfs file needs root, so `gpu_used_mib` is
  usually `null`.
- `top_pss_mib` is the largest per-process PSS among readable processes.
  `pss_note` says how many processes were unreadable (other users' processes).

### Turn status and run status

Every attempted turn ends in `succeeded`, `failed`, `cancelled`, `timed_out` or
`outcome_unknown` (for example a connection lost mid-stream, which is never
retried because the server may have finished the request). `prefix_cache_state`
is derived from the server's `timings`: `cold` (`cache_n == 0`), `partial`,
`full` (`prompt_n == 0` with `cache_n > 0`) or `unknown` (timings missing).

`output_sanity` per turn: `truncated` (`finish_reason == "length"`),
`thinking_leaked` (any `reasoning_content` although thinking is disabled),
`loop_detected` (repeated n-gram shingles) and `empty_response`.

`run_status` is `completed` only if every planned turn succeeded, `partial` if
some succeeded and some did not, `failed` if none succeeded or the pre-launch
command failed (all turns `not_attempted`, warning `pre_launch_failed`), and
`aborted` on interrupt. `warnings` can include `non_maxn_power`,
`power_mode_changed`, `power_mode_unknown`, `throttling_observed`,
`throttle_unknown`, `pre_launch_failed`, `interrupted`, `turn_timeouts`,
`turn_failures`, `gpu_attribution_unavailable` and `pss_partially_unreadable`.
`power_mode_end` is re-read when the run finishes.

## What the columns mean

| Column | Measured by | Meaning |
|---|---|---|
| `protocol_version`, `date`, `scope`, `l4t`, `power_mode`, `power_mode_end`, `config`, `model`, `model_source`, `binary`, `server_args`, `other_load`, `temperature`, `seed`, `sampling`, `max_tokens` | `run_start` / `run_end` | Environment, provenance, sampling, and start/end power mode. |
| `ttft_ms_*` (`p50`/`p90`/`p99`) | client clock | Request sent → first streamed token (answer or reasoning). |
| `icl_ms_*` (`p50`/`p90`/`p99`) | client clock | Inter-chunk latency (`ICL`): gaps between streamed chunks. A chunk can carry several tokens (speculative decoding), so this is not per-token latency. |
| `e2e_ms_*` (`p50`/`p90`/`p99`) | client clock | Request sent → response finished. |
| `decode_tok_s_*` (`p50`/`p90`/`p99`) | llama-server `timings` | Generation speed for the turn. |
| `prefill_cold_tok_s_*`, `prefill_warm_tok_s_*` (`p50`/`p90`/`p99`), `turns_prefill_cache_unknown` | llama-server `timings` | Prompt processing speed split by `prefix_cache_state` (`cold` vs. `partial`/`full`); turns with `unknown` cache state are counted separately and never published as cold. |
| `cold_turn0_status`, `cold_turn0_ttft_ms`, `cold_turn0_prefill_tok_s` | turn 0 | Turn 0 preserved separately as the cold-cache observation and excluded from steady-state aggregates. |
| `draft_acceptance`, `gen_tokens_mean` | llama-server `timings` / `usage` | Accepted draft tokens / drafted tokens, and mean generated tokens across valid samples only (never turning missing counts into `0`). |
| `turns_planned`, `turns_attempted`, `turns_succeeded`, `turns_failed`, `turns_cancelled`, `turns_not_attempted`, `turns_counted`, `failure_counts_by_reason`, `valid_samples_per_metric`, `run_status` | `turn_done`, `run_end` | Failure and sample-size accounting: latency percentiles cover succeeded steady-state turns only, alongside the overall completion rate. |
| `turns_truncated`, `turns_thinking_leaked`, `turns_loop_detected`, `turns_empty` | `turn_done` `output_sanity` | Output-sanity counts across attempted turns (`finish_reason == "length"`, `reasoning_content` leak, n-gram loop, or empty response). |
| `start_mem_avail_mib`, `start_mem_source`, `min_mem_avail_mib`, `peak_mem_used_mib`, `peak_swap_used_mib`, `delta_swap_mib`, `mem_sample_interval_s` | `/proc/meminfo` + telemetry | Pre-load available RAM, min available RAM, max MemTotal − MemAvailable, and swap usage (all in MiB) with sampling interval. |
| `gpu_source`, `peak_gpu_mib`, `peak_pss_mib`, `pss_note` | telemetry samples | GPU attribution (`nvmap:iovmm-clients`, `nvidia-smi:compute-apps`, or `none`) and peak per-process PSS (`smaps_rollup`, MiB); `null`/empty if unreadable without sudo. |
| `peak_temp_c`, `peak_temp_zone`, `throttle_observed`, `throttle_source`, `warnings` | telemetry + `run_end` | Peak thermal reading and named zone, 3-state throttling (`true`/`false`/`unknown`), and deduplicated run validity warnings. |

Memory columns are in MiB (earlier results used MB). Whole-system memory, per-process
PSS and GPU/NvMap figures overlap, so do not add them together.

`power_mode` is read from `/var/lib/nvpmodel/status` and named from
`/etc/nvpmodel.conf`, because the benchmark runs without sudo. It is read again
at the end of the run (`power_mode_end`) so drift is visible.

## Server lifecycle (`serve.sh`)

- **Loopback only.** The container publishes `127.0.0.1:8000:8080`, so the
  server is not reachable from other machines.
- **Ownership.** Containers are started with `--label animula.managed=llm-decode`.
  Before replacing or stopping a container named `animula-llm-decode`,
  `serve.sh` checks that label and exits 1 with an error if something else
  holds that name.
- **Graceful teardown.** `stop` (and a relaunch over our own container) runs
  `docker stop --time 15` then `docker rm`, so in-flight work drains instead of
  being killed mid-prefill. Only if that fails does it fall back to
  `docker rm -f` and print `WARNING: forced_cleanup` to stderr; record that in
  the run's `warnings`.
- **`preflight`.** Read-only and sudo-free: prints `start_mem_avail_mib`,
  `power_mode` and container ownership, warns on a non-`MAXN_SUPER` mode, and
  exits 1 if an unowned container holds the name.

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
- **Telemetry coverage.** GPU/NvMap attribution and some throttle and EMC
  clock nodes are root-only; they show up as `null`, `"unknown"` or are omitted,
  never as `0` or `false`.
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
