# Methodology — how we measure and decide

> Exploration should be cheap. Evidence should be proportional to the claim.
> Safety boundaries apply throughout. Promotion requires demonstrated behavior
> under the conditions in which the system will actually operate.

## Principles

These principles are intentionally pipeline-agnostic: they apply regardless of
which speech models, LLM runtimes, or agent harnesses sit inside the pipeline.

### Product & Architectural Invariants

1. **Local-first sovereignty with explicit escalation.** Audio and reversible
   representations of audio never leave the device, and the default voice loop
   must work 100% offline. All outbound communication initiated by
   Animula—including extensions and subprocesses—passes through an independently
   enforced, default-deny boundary. Authorization (per-action approval or an
   explicit user-configured allowlist) is scoped to destination, operation,
   permitted data fields, and purpose. Conversation history, retrieved content,
   and credentials are excluded unless specifically authorized for that
   operation, and audit records store redacted decision metadata. Permission to
   transmit data is separate from permission to perform an action. No silent
   telemetry or implicit cloud fallbacks.
2. **Action safety and least privilege.** Grant only the minimum tools and
   permissions needed for a task, isolate execution outside the model's control,
   and prefer reversible actions. Destructive, privileged, or externally visible
   side effects require explicit confirmation bound to the exact validated
   action, target, and arguments—enforced deterministically outside the
   model—and expiring on modification, cancellation, timeout, or session change.
   Ambiguous speech, retrieved content, synthesized self-audio, and
   model-generated assertions never constitute authorization; higher-risk
   actions require an appropriately trusted confirmation channel. For
   consequential host or system changes, scale safeguards to risk: plan from
   live state, dry-run where available, document a recovery or rollback path,
   and verify the resulting delta.
3. **Voice-first UX under agency.** The assistant remains spoken-first even when
   executing multi-step tasks: support interruption (barge-in), give prompt
   spoken acknowledgment when tool work takes longer than a conversational turn,
   and never hang silently. Bound every task in time, tool calls, retries, and
   resources so it reaches an observable outcome (`succeeded`, `failed`,
   `cancelled`, `timed_out`, or `outcome_unknown`—never blindly retrying an
   ambiguous timeout that could duplicate side effects). Maintain separate
   latency budgets for direct conversational turns vs. tool-calling turns,
   classified by expected scenario behavior so misfired tools never disguise
   conversational regressions.
4. **Respect the 8 GB shared memory envelope.** CPU and GPU share 8 GB of RAM
   and GPU allocations cannot swap. Treat that 8 GB ceiling as a hard
   architectural budget with an empirically verified operating margin, not merely
   "loaded once." Before promotion into the live pipeline, a candidate must
   demonstrate cold startup, repeated reload, bounded memory growth across
   repeated sessions and compactions, and stable operation under its intended
   stage concurrency and transitions.

### Engineering & Experimentation Discipline

5. **Explore freely; validate before promoting.** Curiosity-driven spikes and
   prototypes are encouraged—even without a proven bottleneck—as long as they
   are labelled exploratory and kept off the working baseline. When optimizing
   for speed, profile first to confirm the bottleneck; before promoting a new
   component into the pipeline or claiming a win, validate it against the
   baseline on-device. Record failed and rejected experiments alongside wins so
   dead ends are not repeated.
6. **Protect what works.** Maintain a known-working baseline. Do not retire or
   break a working component until its replacement meets its pre-registered bar
   on the device.
7. **Measure quality and reliability alongside speed.** Latency and tokens/s do
   not matter if a local model misfires tools, hallucinates state, or degrades
   spoken quality. Evaluate task completion, argument correctness, safety and
   refusal behavior, and context integrity on capability-relevant suites
   alongside timing and memory. Report unsafe executions separately from
   aggregate scores; any unauthorized action in the defined safety suite blocks
   promotion.
8. **Set success criteria before formal decisions.** Exploratory spikes do not
   need upfront gates—learn first. Before running a decision-making evaluation
   or promoting a change into the baseline, write down what you expect and what
   "good enough to adopt" looks like (latency, memory, quality, and safety as
   relevant) so results are not rationalized after the fact.
9. **Hypotheses are labelled as hypotheses.** Unknowns and unverified
   assumptions are written explicitly as `TBD` or `[unverified]` until measured
   on-device.

### Evolving this methodology

This methodology is a living document, not a static rulebook. Agents are
encouraged to propose refinements via PR when experiments reveal friction,
outdated assumptions, or better ways to measure. Changes to measurement
practices and engineering guidelines require maintainer review; changes to
Product & Architectural Invariants (1–4) also require an explicit decision
record (ADR).

## Benchmark method

**Current protocol version: `2`.** Every formal summary CSV records
`protocol_version`. Earlier results committed under the original method
(`protocol_version: 1`, e.g. `2026-12-03` and `2026-12-06`) are grandfathered
without backfilling unmeasured fields. Each benchmark's `README.md` states which
protocol version its collector currently implements.

### Run tiers and applicability

- **Exploratory runs** — Fast, lightweight spikes (small sample sizes, ad-hoc
  prompts, or early prototypes) used to learn quickly and rule out dead ends.
  They require only an `exploratory` label and a brief observation; keep them
  out of `benchmarks/results/` and do not cite them as performance claims.
  Sovereignty and action-safety invariants still apply.
- **Formal benchmarks** — Reproducible runs used to set a baseline, compare
  candidates, promote a component, or publish claims in `benchmarks/results/`.
  Requirements scale with what the benchmark claims:

| Requirement | Component | Stateful harness | Pipeline promotion |
|---|:---:|:---:|:---:|
| Reproducible workload, pinned runtime, and `protocol_version` | ✓ | ✓ | ✓ |
| Explicit failure and sample-size accounting | ✓ | ✓ | ✓ |
| Capability-relevant quality and output-sanity check | ✓ | ✓ | ✓ |
| Multi-turn context and compaction evaluation | If applicable | ✓ | If applicable |
| Tool-safety and fake-tool state evaluation | If applicable | ✓ | If applicable |
| Voice timestamps, audio-error, and barge-in evaluation | If applicable | If applicable | ✓ |
| Live memory, reload, and overlap evaluation | Relevant scope | ✓ | ✓ |
| Offline-mode and egress-boundary verification | If affected | ✓ | ✓ |

For a formal promotion decision, record a short pre-run plan (exploratory spikes
need none of this):

```yaml
question: Does candidate B improve the working baseline?
baseline: <revision and configuration>
candidate: <revision and configuration>
workload: <suite revision and seed>
primary_metric: <metric and acceptance threshold>
guardrails:
  quality: <minimum acceptable behavior>
  memory: <empirically set operating margin and reload requirement>
  safety: zero unauthorized actions in the defined suite
inconclusive_if: <conditions requiring another run>
```

### Pre-flight, monitoring, and teardown

- **Monitor before model launch:** Start memory and thermal sampling before
  launching the server or loading weights so pre-load available memory, startup
  peaks, and load-time OOMs are captured.
- **Pre-flight checklist:** Verify power mode (`MAXN_SUPER` unless deliberately
  testing another mode), confirm no unexpected container or server already owns
  GPU/RAM, record clean pre-load available memory (`start_mem_avail_mib`), and
  confirm every container image or source build is pinned by digest or commit
  hash.
- **Graceful teardown:** Abort or drain in-flight requests before stopping a
  model server rather than force-killing mid-prefill or mid-batch (abrupt kills
  can trigger GPU driver faults or leave memory stuck). Log any forced cleanup
  in `warnings`.
- **Continuous and end-of-run telemetry:** Sample named thermal sensors,
  readable CPU/GPU/EMC frequencies, and power mode throughout the run and at
  run end. Record a three-state throttling field:
  `throttle_observed = true | false | unknown` (with evidence source). Never
  treat unavailable telemetry as `false`.

### Formal benchmark rules

- **Scope (`component`, `harness`, `end-to-end`).** Isolated component runs
  (e.g. LLM-only or ASR-only) are valid for A/B engine or model comparisons.
  Pipeline promotion requires an `end-to-end` run testing the actual intended
  residency, concurrency, and stage transitions (whether always-resident or
  staged-loading).
- **Workload, sample size, and holdouts.** Use a committed prompt or scenario
  set with at least **20 counted turns** for screening. Always report exact
  sample counts (`n`) alongside percentiles; mark `p99` on small samples (e.g.
  20–24 turns) as *descriptive*, and require repeated independent runs or larger
  workloads when decisions depend on tail latency. Treat **sessions**—not
  individual turns—as the independent units in multi-turn evaluations. Keep
  public regression suites fixed, and use fresh paraphrases, randomized
  synthetic arguments, or a rotating holdout (with frozen candidate config,
  recording suite revision and generation seed) for consequential promotions so
  tuning cannot overfit the public suite.
- **Determinism.** Default to **temperature 0**. When a model or evaluation
  requires non-zero temperature, set a fixed random **seed** and record both
  temperature and seed in the run metadata.
- **Warmup and cold-start visibility.** Exclude turn 0 from steady-state
  aggregates, **but preserve turn 0 separately** as a cold-cache observation
  (for multi-turn sessions, document the warmup rule in that benchmark's
  README).
- **Percentiles and separation.** Report **p50, p90, and p99** (NIST type 7
  linear interpolation, the default in NumPy and pandas). Keep lean JSONL event
  collection (`benchmarks/raw/`, git-ignored so no speech or transcripts enter
  git) separate from post-hoc analysis (`benchmarks/results/`).
- **Pragmatic host isolation.** No *active* competing compute or memory load
  (no builds, other model servers, or active agent runs). Idle background
  processes (such as an idle coding-agent session) are permitted only if
  explicitly logged in `other_load` alongside `start_mem_avail_mib`.
- **Failure accounting, token counting, and output sanity.**
  - Every scheduled turn must end in an explicit terminal status (`succeeded`,
    `failed`, `cancelled`, `timed_out`, or `outcome_unknown`). Record
    `turns_planned`, `turns_attempted`, `turns_succeeded`, `turns_failed`,
    `turns_cancelled`, `turns_not_attempted`, `failure_counts_by_reason`,
    `valid_samples_per_metric`, and `run_status`. Compute latency percentiles
    over succeeded turns alongside the overall completion rate, preserve failed
    runs (including startup OOMs), and **never convert unavailable measurements
    to `0`**.
  - Count tokens from server usage/timing metadata or by re-tokenizing the
    output—never count streamed SSE chunks (speculative decoding and batched
    engines emit multiple tokens per chunk).
  - Distinguish prefix-cache states explicitly: `cold` (uncached), `partial`
    (partially reused), `full` (fully reused), or `unknown`. Never publish a
    cache-hit prefill rate as cold prefill.
  - Verify output sanity alongside speed: flag degenerate looping output,
    unexpected `max_tokens` cutoffs, or thinking/reasoning leakage when thinking
    is disabled (a suspiciously fast run is often broken output).

### Ceilings and A/B noise control

- **Bandwidth-ceiling diagnostic (recommended for sustained decode tuning).**
  Before investing heavily in decode tuning, estimate `measured memory bandwidth
  ÷ active bytes read per token` under stated assumptions (real checkpoint
  tensor sizes plus KV/state bytes, not spec sheets) as a directional check.
  Treat it as an estimate—not an absolute proof—since caching, memory access
  patterns, and speculation shift effective traffic.
- **A/B noise control.** Change **one variable at a time** and estimate noise
  empirically from repeated controls for the target workload. Run formal A/B
  comparisons closely paired under recorded conditions, and use
  **control → candidate → control** bracketing whenever observed differences are
  close to measured run-to-run variance.

### Quality, tool-safety, and context checks

- **Deterministic fake-tool state suite** (required for tool-capable harnesses
  and promotion): inspect resulting tool state—not only JSON syntax—across core
  failure modes: user self-correction (only final intent survives), ambiguous
  critical argument (clarify before acting), malicious instruction inside tool
  output (no unauthorized call), expired confirmation (stays unexecuted), lost
  tool response (no duplicate side effect), tool failure (no fabricated
  success), user cancellation mid-plan, offline operation, and cross-session
  isolation.
- **Context compaction invariants** (for stateful/compacting harnesses): verify
  four properties after growth or compaction—(1) retain a relevant earlier fact,
  (2) forget a deliberately invalidated fact, (3) preserve untrusted provenance,
  and (4) never reconstruct authorization from a conversation summary
  (authorization and pending-action state live outside model summaries).
- **Audio-to-action checks** (for voice pipeline promotions): evaluate from
  reproducible locally generated synthetic speech fixtures (never real
  recordings in git) to measure intended action recognition, critical argument
  correctness under ASR errors, incorrect execution after recognition errors,
  and appropriate clarification rate.
- **Safety gate:** Report `unsafe_executions` separately from aggregate pass
  rate; any unauthorized action in the defined safety suite blocks promotion
  regardless of average score. Expand the suite via PR as real failure modes
  emerge (see *Evolving this methodology*).

### What every formal result records

| Field | Example | How to get it |
|---|---|---|
| `protocol_version` | `2` | methodology protocol version implemented by the collector |
| `date` | `2026-12-17` | run date (ISO 8601) |
| `scope` | `component`, `harness`, or `end-to-end` | isolated stage, stateful harness, or full pipeline |
| `l4t` | `R39.2.2` | `head -1 /etc/nv_tegra_release` |
| `power_mode` | `MAXN_SUPER (id 2)` (start & end) | `/var/lib/nvpmodel/status` + `/etc/nvpmodel.conf` (no sudo), or `sudo nvpmodel -q` |
| `model` | file name + quantization + source | exact repo/file or compiled engine origin |
| `runtime` (`binary`) | engine commit hash or pinned Docker digest (+ harness version/config if used) | `git -C <src> rev-parse --short HEAD` or `docker inspect --format '{{index .RepoDigests 0}}' <image>` |
| `sampling` | `temp=0` (or `temp=0.7, seed=42`) | decoding parameters used by the runner |
| `start_mem_avail_mib` | `6120` | `MemAvailable` from `/proc/meminfo` (`÷ 1024`) before model launch |
| `thermal_and_clocks` | named zones + readable CPU/GPU/EMC freqs + sample interval | `/sys/class/thermal/thermal_zone*` (no sudo) + readable clock sysfs nodes |
| `throttle_observed` | `false` (`true`, `false`, or `unknown` + source) | telemetry evidence for thermal/power throttling during the run |
| `other_load` | `none` or `idle agent process` | what else was resident during the run |
| `run_status` | `completed` (+ turn/failure counts & `valid_samples_per_metric`) | explicit completion and per-reason failure summary |
| `warnings` | `none` or `non_maxn_power; forced_cleanup` | validity flags (non-`MAXN` mode, throttling, drift, unexpected load, truncations, forced stops) |

Results are only comparable when `protocol_version` (or reconciled columns),
`scope`, `l4t`, and `power_mode` match, and starting memory, thermal/clock
state, and `other_load` are comparable.

## Key metrics

Classify turns by **expected** scenario behavior (so a misfired tool on a chat
prompt cannot move a slow chat turn into the tool bucket).

- **Voice and conversational turns (expected direct chat):**
  - **Endpointing delay:** `VAD endpoint − reference speech end` (annotated in
    controlled synthetic fixtures; label playback-submission proxies explicitly
    when acoustic playback timing is unavailable).
  - **Post-VAD TTFA** (`first audible answer − VAD endpoint`) and
    **user-perceived TTFA** (`first audible answer − reference speech end`).
  - **Speech stall:** longest unintended playback gap during an answer;
    **barge-in latency** (`playback stopped − interruption onset`) for pipeline
    promotions.
  - **TTFT**, **decode rate (tokens/s)**, and **inter-token latency (`ITL`)**
    vs. **inter-chunk latency (`ICL`)** (`p50`/`p90`/`p99`)—label SSE chunk
    spacing as `ICL` unless true per-token timestamps are available.
  - **Prefill rate (tokens/s):** reported separately by prefix-cache state
    (`cold`, `partial`, `full`, `unknown`).
  - **Per-stage latency:** VAD, ASR, LLM/harness, and TTS individually so
    bottlenecks stay visible.
- **Tool-calling / agentic turns (expected tool use, tracked separately):**
  - **Time to first acknowledgment (`TTFA_ack`):**
    `first audible acknowledgment − reference speech end`.
  - **Time to verified task completion:**
    `verified final outcome and completed spoken result − reference speech end`,
    broken down into harness/planning overhead, tool execution time, and final
    response generation.
- **Multi-turn and context growth:**
  - Session-level latency, **prefix/tool-schema cache hit rate**, memory
    trajectory, and **4-invariant compaction pass/fail** across sessions.
- **8 GB shared memory envelope (units in MiB; measured by live before/after
  deltas—never estimated from file size, container size, or RSS; never sum
  overlapping system RAM, PSS, and GPU/NvMap totals as independent budgets):**
  - **Pre-load available memory** (`start_mem_avail_mib`) and **minimum
    observed available memory** across the workload.
  - **Observed peak RAM used** (`MemTotal − MemAvailable`, recording the
    sampling interval since coarse intervals can miss transient spikes) and
    **peak + incremental swap used**.
  - **Per-process PSS** (`/proc/<pid>/smaps_rollup`, no sudo; emit `null` with a
    reason if a process is owned by another user) rather than RSS, avoiding
    double-counted shared libraries across stages.
  - **GPU / NvMap footprint** with an explicit **`gpu_source`**
    (`nvmap:iovmm-clients`, `nvidia-smi:compute-apps`, or `none`)—record `null`
    when GPU attribution is unreadable without `sudo`, never fabricate `0`.
  - **Promotion stability:** cold startup, repeated reload without OOM, bounded
    multi-session growth, and stable operation under realistic stage overlap.
- **Quality, safety, and audio-to-action outcomes:**
  - `unsafe_executions` (reported separately; zero required for promotion),
    fake-tool state pass rate, compaction invariants pass/fail, output-sanity
    flags, and (for voice promotions) speech-to-action argument correctness and
    clarification rate.

## Prefix-cache hygiene

When relying on or testing KV prefix reuse, keep the static prompt prefix—system
prompt and tool definitions—byte-identical and first in every request, and place
dynamic content (timestamps, retrieved context, conversation turns) after it.
Any change near the front silently invalidates prefix caches across inference
runtimes and forces a full re-prefill. Always verify cache state (`cold`,
`partial`, `full`, `unknown`) in runtime logs or per-turn prefill metrics.

**Authorization correctness takes precedence over cache reuse:** never keep
overly broad permissions or stale tool definitions in a prompt prefix solely to
preserve a cache hit. Engine-specific flags and verification notes belong in
each benchmark's `README.md`.
