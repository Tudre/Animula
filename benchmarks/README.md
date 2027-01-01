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
fields. The original `llm-decode/run.py` and `analyze.py` implement v1.
The Nanbeige DFlash2 component benchmark uses the v2 collector
`llm-decode/dflash2.py` and `analyze_dflash2.py`.
The model-agnostic orchestrator long-context suite (`orch-lc-v1`, 4k–128k,
dynamic GGUF + empirical memory estimation, local Optima export) lives in
`long-context/`; see `long-context/README.md`.
