# Animula

An on-device, privacy-first voice assistant for the NVIDIA Jetson Orin Nano 8GB.

Speech goes in, speech comes out, and nothing leaves the device: voice activity
detection, speech recognition, the language model and speech synthesis all run
locally. The privacy claim is meant to be **architectural and auditable**:
there is no network path for audio or transcripts to leave the device. This repo
is public so that claim can be checked.

## Status

The device was moved to JetPack 7 (L4T R39.2.2, CUDA 13.2) in November 2026 and
the pipeline is being rebuilt and re-measured on it. Earlier JetPack 6 results are
not published here because they were not recorded with the method below; numbers
appear in `benchmarks/results/` as they are re-measured.

## Layout

```
AGENTS.md                 rules for coding agents (and humans) working here
docs/
  methodology.md          how we measure and decide
  system-under-test.md    hardware, software versions, pipeline components
benchmarks/               benchmark scripts, prompt sets and result CSVs
src/                      pipeline code
```

## Pipeline

VAD → ASR → LLM → TTS, all on the Jetson. Components are listed in
`docs/system-under-test.md`.

## Contributing

Issues and pull requests are welcome. Every performance claim must come with a
benchmark result recorded as described in `docs/methodology.md`.

## License

GNU Affero General Public License v3.0 (AGPL-3.0). See `LICENSE`. If you modify
Animula and distribute it or run it as a network service, you must publish your
changes under the same license.
