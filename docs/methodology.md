# Methodology — how we measure and decide

## Principles

1. **Profile before optimizing.** No component swap or new technique without
   pipeline profiling showing that component is the actual bottleneck.
2. **Protect what works.** A working component is not replaced without a clear
   improvement thesis and data.
3. **Pre-register.** Write down the expected result and the go/no-go threshold
   *before* running an experiment.
4. **Hypotheses are labelled as hypotheses.** Unknowns are written as TBD.
5. **Sovereignty is architectural.** The property to protect is "there is no
   network path for audio or transcripts to leave the device". Any change that
   would add such a path is out of scope.

## Benchmark method

- At least **20 turns** per run with a **fixed prompt set** (committed in the
  benchmark's folder).
- **Temperature 0.**
- **Drop the first turn** from aggregates (cold-cache effects).
- Report **percentiles** (p50, p90, p99; NIST type 7, i.e. the default linear
  interpolation in numpy and pandas), not only means.
- **Separate collection from analysis.** The run script only records a lean JSONL
  event stream with timestamps; all arithmetic and plotting happen afterwards in
  an analysis script. This keeps measurement overhead low and lets anyone re-run
  the analysis on the raw data.
- **Nothing else running.** No other agent, build or service load during a run.

### What every result records

| Field | Example | How to get it |
|---|---|---|
| date | 2026-12-03 | |
| l4t | R39.2.2 | `head -1 /etc/nv_tegra_release` |
| power_mode | MAXN_SUPER (id 2) | `/var/lib/nvpmodel/status` + `/etc/nvpmodel.conf` (no sudo), or `sudo nvpmodel -q` |
| model | file name + quantization + source | |
| binary | llama.cpp commit hash or pinned Docker image digest | `git -C <src> rev-parse --short HEAD` or `docker inspect --format '{{index .RepoDigests 0}}' <image>` |
| other_load | none | what else was running |

Results are only comparable when L4T version and power mode match.

## Key metrics

- **TTFA — time to first audio:** from end of user speech (VAD end-of-utterance)
  to the first audio sample played. The number a user actually feels.
- **TTFT — time to first token** of the LLM response.
- **Decode rate** (tokens/s) of the LLM.
- **Per-stage latency**: VAD, ASR, LLM, TTS, so the bottleneck is visible.
- **Memory**: peak used memory during a run (8 GB is shared by CPU and GPU).

## llama.cpp note

The system prompt must be byte-identical and come first in every request,
otherwise prompt caching silently misses. Verify cache hits in verbose
`llama-server` logs.
