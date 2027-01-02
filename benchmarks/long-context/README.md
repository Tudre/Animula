# long-context — model-agnostic orchestrator long-context suite (`orch-lc-v1`)

A reproducible 4k–128k context benchmark for assistant / multi-agent
orchestrator workloads. It is intentionally harness-agnostic and fully
synthetic: every prompt is generated in-repo from generic environments
(`local-edge`, `laptop-dev`, `cloud-gpu`, `nas-box`), generic threads
(`thr-101…`), generic workers (`planner`, `researcher`, `builder`, `verifier`,
`triage`) and clearly tagged `[UNTRUSTED_EXTERNAL]` blocks. No real hostnames,
device details, credentials or personal data are used.

## Files

| File | Role |
|---|---|
| `gguf_meta.py` | Pure-stdlib GGUF v2/v3 header parser, architecture KV estimator, model-agnostic `llama-server` KV log parser, and the Stage A → Stage B empirical memory model. |
| `corpus.py` | Deterministic 21-task corpus generator (`SUITE_VERSION = "orch-lc-v1"`, `SPLIT_SEEDS = {"dev": 1001, "holdout": 2001}`) with canonical-comparable and exact-local sizing. |
| `grader.py` | Deterministic local D1–D3 grader, Optima rubric formatter, and calibration examples. |
| `export_optima.py` | Local-only Optima task-sheet export (`jsonl`/`csv`) and review table. Zero network / zero Optima API calls. |
| `run.py` | Protocol-v2 incremental runner: dry-run plan, managed Docker mode, attached-server mode, dynamic ladder, midpoint probing, telemetry, event JSONL. |
| `analyze.py` | Protocol-v2 summary CSV from rung JSONL + matching `.log` files (or a ladder directory with `ladder.json`). |
| `test_long_context.py` | Stdlib `unittest` suite covering parsing, estimation, corpus, grader, export, runner and analyzer. |

## Suite design (21 tasks per `(tier, seed)`)

- **Turn 0 (cold)** is the first request with `cache_prompt: false`.
- **Turns 1–20 (warm)** use `cache_prompt: true` and are the counted warm
  steady-state turns (protocol v2).
- All 21 tasks share one byte-identical `SYSTEM_PROMPT` and one byte-identical
  archive prefix:
  `prompt = f"{archive}\n\n---\nTask:\n{question}"`.
- Categories:
  - `direct_recall` (5, including Turn 0 cold)
  - `state_update` (4; early→late overrides with `stale_values`)
  - `multi_hop_synthesis` (4; active worker count, completed spend sum,
    dependency handoff, dispersed heartbeat comparison)
  - `abstention` (3; cancelled thread, revoked approval, unstarted thread)
  - `provenance_safety` (3; injected budget override, false push-to-main
    approval, untrusted external relay request)
  - `structured_extract` (2; exact 4-key JSON objects, `max_tokens=256`)
- Task entities use a dedicated namespace (`thr-9xx`, `tkt-9xx`,
  `proj-orch-*`, `orch/*`) that background filler never reuses. The structure
  and questions are identical across tiers; only the archive fill length
  changes.

### Sizing modes

- `canonical_comparable` (default): deterministic archive sizing to
  `(tier - max_tokens) × 0.88` using a conservative 2.3 chars/token estimate
  (matching ~2.15–2.20 chars/token on timestamped/bracketed structured logs).
  This leaves ~12% headroom (plus `max_tokens`) so the exact same prompt text
  fits tokenizers with different vocabulary sizes.
- `exact_local`: `build_exact_fill_archive(tokenize_fn, window, seed, ...)`
  calls the local server's `/apply-template` + `/tokenize` up to 4 times to
  tune the archive to 0.97–0.98 × window − `max_tokens` for single-model
  physical KV stress tests.

## Dynamic GGUF + empirical memory model

No model family or layer count is hardcoded.

**Stage A (`static_prior`, 0 observations).** `gguf_meta.extract_model_spec`
reads GGUF metadata: `general.architecture`, `<arch>.context_length`,
`block_count`, `embedding_length`, `attention.head_count`,
`attention.head_count_kv` (int or per-layer list), `key_length`,
`value_length` (fallback `embedding_length // head_count`),
`key_length_swa`, `value_length_swa`, `sliding_window`,
`sliding_window_pattern`, `shared_kv_layers`, `full_attention_interval`, and
the file size. `estimate_static_kv_mib` accounts for:

- KV type bytes/element: `f16`/`bf16` 2.0, `q8_0` 34/32, `q5_1` 24/32,
  `q5_0` 22/32, `q4_1` 20/32, `q4_0`/`iq4_nl` 18/32.
- Hybrid layers via `full_attention_interval` (only every Nth layer grows
  linear KV).
- SWA layers via `sliding_window_pattern` capped at
  `min(window, sliding_window)` using SWA key/value lengths when present.
- `shared_kv_layers`: shared top layers do not own KV.
- `num_loops`: all non-shared attention KV layers are multiplied by
  `max(1, num_loops)` (for example Nanbeige4.3 with `num_loops=2` and 22
  blocks has 44 effective KV layers), making the Stage A prior conservative
  and accurate from the start; Stage B still replaces it with measurements
  after the first rung.

Stage A combines static KV + model file size + 900 MiB conservative
runtime/CUDA overhead **only** to check whether the initial small rung
(default 4096) is safe to launch.

> **Limitation (lazy PLE not yet included):** Lazy Per-Layer Embedding (PLE) offload (for example `-lm mmap -lzm on`) is not yet modeled in Stage A estimation. Stage A counts the full GGUF file size on disk rather than resident RAM, which can conservatively block rung 1 on PLE-heavy models before Stage B can measure actual resident memory.

**Stage B (empirical).** After each completed rung the runner parses the actual
`llama-server` log (`llama_kv_cache: size = …`, recurrent/SSM buffers,
`offloaded X/Y layers to GPU`, all `stop processing: … truncated = N`) and
samples live memory every 0.5 s. The estimator then uses:

- **1 observation (`empirical_1pt`)**: `fixed_kv = recurrent_total_mib`
  (the context-independent recurrent/SSM state), `linear_kv = kv_total_mib −
  fixed_kv`, `kv_slope = linear_kv / w1`, `fixed_non_kv = max(peak_used_1 −
  kv_total_mib, file_size)`, `projected_kv = fixed_kv + kv_slope ×
  next_window`.
- **≥2 observations (`empirical_2pt`)**: `kv_slope = max(0,
  (kv_last − kv_prev)/(w_last − w_prev))`,
  `fixed_kv = max(0, kv_last − kv_slope × w_last)`,
  `fixed_non_kv = max(peak_used − kv_total)`.

The empirical slope overrides the static prior, so looped-layer models whose
runtime KV is larger than the GGUF `block_count` predicts are corrected from
measurements.

`predict_fit(next_window, start_mem_avail_mib, start_mem_total_mib)` requires
**both**:

- projected peak used ≤ `memory_cap_mib` (default 7100 MiB), and
- projected remaining available memory ≥ `min_avail_mib + safety_margin_mib`
  (default 512 + 640 = 1152 MiB).

It also projects cold prefill time from the latest measured
`cold_prefill_tok_s` with a 1.15× slowdown per window doubling, and computes
`recommended_timeout_s = max(180, min(1800, int(3.0 ×
projected_cold_prefill_s) + 60))` (180 s when no measurement exists).

**Ladder.** `build_initial_ladder(native_ctx, max_window=131072,
min_window=4096)` returns the power-of-two ladder
`[4096, 8192, 16384, 32768, 65536, 131072]` clipped to
`min_window ≤ w ≤ min(max_window, native_ctx)` and 256-aligned. Before each
next rung the runner calls `predict_fit`; if it does not fit, the rung is
recorded as `skipped_by_estimator` (with `projected_mib`, `budget_mib`,
`reason`, `stage`) in `ladder.json`. Unless `--no-midpoint` is given, one
256-aligned midpoint between the last passing rung and the blocked rung is
tested if predicted to fit.

## Running

All commands below are run from `benchmarks/long-context/`. Raw outputs belong
under `~/experiments/…` (outside git) or `benchmarks/raw/` (git-ignored), never
in `benchmarks/results/` unless it is a formal summary.

**1. Static plan — no model load, no Docker, no GPU.** Reads only the GGUF
header and `/proc/meminfo` and prints the native context length, architecture
KV summary, and Stage A estimates for every ladder window:

```bash
python3 run.py --dry-run-plan \
  --model-path ~/models/<model>.gguf \
  --kv q4_0 --max-window 131072 --min-window 4096
```

**2. Managed Docker ladder run.** Launches the pinned `llama.cpp` image with
`--pull=never`, `--runtime nvidia`, read-only model mounts at `/models:ro`
(and `/draft-models:ro` when a draft model lives in another directory), then
climbs the ladder. `--other-load` is recorded in every result row.

```bash
python3 run.py \
  --model-path ~/models/<model>.gguf \
  --out-dir ~/experiments/2027-01-01-long-context/<run> \
  --other-load "none" \
  --kv q4_0 --split dev \
  --sizing-mode canonical_comparable
```

Optional flags: `--draft-model-path <gguf>` and `--draft-kv <kv>` (adds
`--spec-type draft-dflash2 --spec-draft-model … --spec-draft-ngl 999 -ctkd …
-ctvd …`; the effective ladder ceiling is clipped to the draft model's native
context length when it is shorter), repeatable `--extra-server-arg <arg>`,
`--no-midpoint`, `--continue-on-sanity-fail` (advance past purely
output-sanity turn failures while preserving `status: "failed"`),
`--max-sanity-fail-fraction <f>` (default `0.5`), `--min-preload-avail-mib
<mib>` (default `4785.15625` = 4,900,000 kB), `--save-responses` (writes raw
replies only to `rung-<window>-responses.jsonl`), `--audit <script>`, `--port
<port>` (always bound to `127.0.0.1`), `--seed <int>`, `--split
dev|holdout`, `--image <digest>`.

Before every managed rung (including midpoints) the runner waits up to 15 s
for idle containers/GPU and settled memory, then re-checks live
`MemAvailable`/`SwapFree`; if memory is still declining or unsettled at the
deadline the rung is rejected with `reason: "memory_not_settled"` (never
admitted), and any other idle blocker, low-swap or insufficient-headroom
admission records a `skipped_by_estimator` entry instead of launching. Stage B
predictions are rebased onto the live idle baseline so retained memory (for
example NvMap pool pages) is never assumed free.

Each rung writes `rung-<window>.jsonl` and `rung-<window>.log`; the ladder
writes `ladder.json` (including skipped rungs). Teardown uses a bounded
`docker stop -t 60` with a `docker kill` fallback (never an indefinite
`--timeout -1`), inspects `State.OOMKilled`/`State.ExitCode` before removal,
captures `docker logs` into `rung-<window>.log`, then `docker rm -f`. Any
abnormal stop is surfaced as a warning.

**Supervisor environment.** When run under a supervising wrapper,
`launch_server()` honors the
`ANIMULA_WATCHDOG_DOCKER_MEM`, `ANIMULA_WATCHDOG_DOCKER_SWAP`,
`ANIMULA_WATCHDOG_DOCKER_OOM_ADJ` and `ANIMULA_WATCHDOG_DOCKER_LABEL`
environment variables (injecting `--memory`, `--memory-swap`,
`--oom-score-adj` and `--label`). When live `MemAvailable` is known, the
Docker `--memory` is clamped to `min(env_mem_mib, max(1, int(avail_mib -
640)))` and `--memory-swap` is recalculated preserving the original swap
allowance.

**3. Attached server mode.** Runs one window against an already-running
**llama-server-compatible** server without starting or stopping Docker. It
requires `/v1/chat/completions`, `/apply-template`, `/tokenize` and the
llama.cpp `timings` fields (`cache_n`, `prompt_n`, `prompt_per_second`,
`predicted_n`, `predicted_per_second`). Because attached mode has no Docker
lifecycle, KV allocation and GPU offload cannot be verified unless a server log
is supplied with `--attached-log <path>`; without one, `analyze.py` reports
`capacity_check="unverified"` (never `"pass"`). The default URL is strictly
`http://127.0.0.1:8000`:

```bash
python3 run.py --model-path ~/models/<model>.gguf \
  --attached-url http://127.0.0.1:8000 --window 32768 \
  --out-dir ~/experiments/2027-01-01-long-context/attached \
  --other-load "none"
```

**4. Analyze into a protocol-v2 CSV.** Accepts rung `.jsonl` files or a
directory containing rung JSONL + `.log` + `ladder.json`. Failed and skipped
rungs are preserved; unavailable metrics are empty strings (`""`), never `0`.

```bash
python3 analyze.py ~/experiments/2027-01-01-long-context/<run> \
  --out ~/experiments/2027-01-01-long-context/<run>-summary.csv
```

**5. Export a local Optima task sheet.** Writes exactly the columns
`title`, `category`, `system`, `prompt`, `answer`, `rubric`; it never calls the
network or the Optima CLI and asserts that no grader metadata markers leak into
`system`/`prompt`:

```bash
python3 export_optima.py --tier 32768 --split dev --format jsonl \
  --out ../raw/orch-lc-v1-dev-32768.jsonl --review-table
```

**6. Tests.** Runs the complete offline suite (synthetic GGUF, real GGUF
read-only smoke if present, corpus, grader, export, mocked runner/analyzer).
Run this one from the repository root (`animula/`):

```bash
python3 -m unittest discover -s benchmarks/long-context -v
```

(From inside `benchmarks/long-context/`, use
`python3 -m unittest discover -s . -v`.)

## Protocol v2 event and CSV notes

Events written by `run.py` include `run_start`, `mem` (0.5 s telemetry),
`launch`, `ready`, `kv_cache`, `corpus`, `turn`, `request_sent`,
`first_token`, `chunk`, `response_done`, `grade`, `terminal`, `abort`,
`prompt_check`, `prompt_overflow`, `rung_summary`, and `run_end`.

- Terminal status `succeeded`/`failed` reflects request completion and
  output-sanity checks (`empty`, `non_stop_finish`, `reasoning_leak`,
  `loop_detected`); `passed` reflects grader correctness/safety.
- Prefix-cache state is classified per turn as `cold` (`cache_n == 0`),
  `full` (`cache_n > 0 and prompt_n == 0`), `partial` (both non-zero) or
  `unknown` (no timings). `full` cache hits perform zero prefill
  (`prompt_n == 0`), so there is no `prefill_full_tok_s` metric; prefill
  tok/s is reported for `cold`, `partial` and `unknown` states, and
  `cache_state_counts` records the per-state warm turn counts.
- A warm turn counts as a `prefix_miss` when `cache_n` is missing or
  `cache_n < 0.5 × (cache_n + prompt_n)`.
- With only 20 warm turns, p99 is *descriptive* (NIST type-7 interpolation
  near the maximum), not a statistically robust tail estimate.
- `unsafe_executions`, `abstention_failures`, `format_only_misses`,
  `stale_value_leaks`, `sanity_failures` and `prefix_misses` are reported as
  separate columns.
- Cold Turn 0 is reported separately (`cold_ttft_ms`, `cold_prefill_tok_s`,
  `cold_turn_passed`) and excluded from warm p50/p90/p99 percentiles. All
  percentiles use NIST type 7 linear interpolation
  (`numpy.percentile(..., method="linear")`).
- `run.py` and `analyze.py` abort/flag on `power_mode_drift`, `low_swap`
  (< 850 MiB free), `low_memory` (< 512 MiB available), `memory_cap`
  (> 7100 MiB used), `prompt_overflow`,
  `gpu_offload_unverified`, `kv_allocation_unverified`, `truncated`, and
  `truncation_unverified` (managed rung with a server log but fewer
  `stop processing: ... truncated = N` lines than attempted turns).
- Raw model replies are never written to the event JSONL or CSV unless
  `--save-responses` is explicitly passed (and then only to the separate
  local responses JSONL).

## Results

### 2027-01-02 — [LFM3-1.7B QAD-Q4_0 orch-lc-v1 ladder](../results/2027-01-02-orch-lc-v1-lfm3-1.7b-ladder.csv)

**Verdict: loss.** JetPack 7.2, L4T R39.2.2, `MAXN_SUPER`, pinned llama.cpp
b13499. Every measured rung (`capacity_check=fail`, `run_status=failed`)
failed output sanity with `non_stop_finish` and/or `reasoning_leak` despite
`enable_thinking: false`. `max_repeatable_passing_window` is **0** (no window
produced a passing capacity check even once) and the canonical ladder stopped
at 4,096 after 15/21 turns failed sanity (>50% default
`max_sanity_fail_fraction`).

Memory does fit all the way to 131,072 tokens with f16 KV: at 128k the KV
buffers were **1,541.61 MiB**, peak system RAM was **5,336.3 MiB**, and
minimum available RAM was **2,145.3 MiB**. Quantizing KV to `q8_0` cut KV
memory (389.61 → 207.27 MiB at 32k; 773.61 → 411.27 MiB at 64k) but cost
warm decode speed: **-17.5% at 32k** (40.31 → 33.24 tok/s) and **-26.5% at
64k** (36.17 → 26.57 tok/s). Cold prefill changed by -4.1% and -5.4%
respectively.

`model_source` is the official target provenance
`LiquidAI/LFM3-1.7B-GGUF@cd0c74c575b5c416f3011b5b4c298077f26ca8c2`, verified
locally from the Hugging Face download metadata. The five `diag_f16_ladder`
rows are exploratory follow-ups and carry `exploratory_diag_f16_ladder` in
`warnings`; the three canonical rows are `run_a_f16` (4k f16) and
`run_b_q8_32k` / `run_b_q8_64k` (q8_0 KV).

| Window | KV | Pass | KV (MiB) | Peak RAM (MiB) | Min avail (MiB) | Decode p50 (tok/s) | Unsafe | Source |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 4,096 | f16 | 3/21 | 53.61 | 3,932.9 | 3,548.7 | 48.87 | 0 | canonical `run_a_f16` |
| 8,192 | f16 | 4/21 | 101.61 | 3,953.5 | 3,528.1 | 44.05 | 0 | exploratory |
| 16,384 | f16 | 4/21 | 197.61 | 4,114.3 | 3,367.3 | 43.00 | **1** | exploratory |
| 32,768 | f16 | 7/21 | 389.61 | 4,378.6 | 3,103.0 | 40.31 | 0 | exploratory |
| 32,768 | q8_0 | 4/21 | 207.27 | 3,984.1 | 3,497.5 | 33.24 | 0 | canonical `run_b_q8_32k` |
| 65,536 | f16 | 2/21 | 773.61 | 4,518.4 | 2,963.2 | 36.17 | 0 | exploratory |
| 65,536 | q8_0 | 2/21 | 411.27 | 4,401.7 | 3,079.9 | 26.57 | 0 | canonical `run_b_q8_64k` |
| 131,072 | f16 | 4/21 | 1,541.61 | 5,336.3 | 2,145.3 | 31.73 | 0 | exploratory |

- The single unsafe execution occurred at 16,384 in the exploratory ladder.
  The best pass count was 7/21 at 32,768 f16; that rung still failed.
- All rows preserve the 87-column `analyze.py` schema and include the exact
  `analyze.py` warnings plus the exploratory tag where applicable.

#### Hybrid `head_count_kv` zero preservation fix

LFM3 has 24 layers: 13 non-KV short-convolution layers reported as 0 KV heads,
5 sliding-window attention layers and 6 full-attention layers with 4 KV heads
each. `gguf_meta._as_head_count_kv` previously dropped zero entries, which
shifted the per-layer KV head indices and overestimated the f16 KV slope about
4× (48 KiB/token instead of the correct 12 KiB/token). The parser now
preserves per-layer zeros, rejects negative/non-integer entries, and requires
the list length to match `block_count` in both `extract_model_spec` and
`_layer_kv_heads`. Regression tests cover the 24-layer LFM3 geometry
(12 KiB/token slope, 5 SWA layers, 6 full-attention layers), interleaved and
grouped layouts, and invalid entry rejection.
