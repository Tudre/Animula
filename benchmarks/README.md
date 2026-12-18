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
fields. Note: the `llm-decode/` collector and analyzer implement
`protocol_version: 2` (explicit per-turn terminal status and failure
accounting, `run_start` / `telemetry` / `run_end` events, MiB memory fields,
thermal and throttle telemetry). `analyze.py` still reads legacy `v1` JSONL
streams (`mem`, `response_done`, no `protocol_version`), but never reports them
as `completed` because they carry no `run_end`.

## Checks (CPU-only)

Synthetic tests cover the protocol rules without loading a model: missing
terminal events, missing timings (kept `null`, never `0`), warmup failure
visibility, output-sanity flags, the unsafe-execution safety gate, and CSV
validation (committed `v1` results stay valid; `v2` results are strict; raw
prompt / response / transcript / audio columns are rejected). They need only
Python 3 and `numpy`:

```bash
python3 -m unittest discover -s benchmarks/tests -v
```

Validate result CSVs directly:

```bash
python3 benchmarks/llm-decode/analyze.py --validate benchmarks/results/*.csv
```
