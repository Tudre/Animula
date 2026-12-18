# Benchmarks

Method: `docs/methodology.md`.

```
benchmarks/
  <name>/                 one folder per benchmark (e.g. llm-decode, ttfa)
    run.py                collects: writes a JSONL event stream, no arithmetic
    analyze.py            analyses: reads JSONL, computes percentiles, plots
    prompts.txt           the fixed prompt set
  results/
    YYYY-MM-DD-<name>-<short-desc>.csv    summary results (committed)
  raw/                    raw JSONL logs (git-ignored, kept on the device)
```

Raw logs stay out of git because they can contain transcribed speech.
`results/` holds formal benchmark summaries only (timings, memory figures,
quality/safety counts where applicable, and the metadata fields listed in
`docs/methodology.md`); exploratory runs stay out of `results/`.

Formal results record `protocol_version` (currently `2` in
`docs/methodology.md`). Existing `2026-12-03` and `2026-12-06` CSVs are
grandfathered under `protocol_version: 1` without backfilling unmeasured
fields. Note: the current `llm-decode/` collector (`run.py` / `analyze.py`)
still implements `v1` and will be upgraded to `v2` (pre-launch monitoring,
explicit turn failure accounting, thermal/clock telemetry, and loopback-only
serving) before the next formal run.
