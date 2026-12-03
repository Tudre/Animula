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
Summary CSVs contain only timings, memory figures and the metadata fields listed
in the methodology.
