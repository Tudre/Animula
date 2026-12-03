# System under test

What the benchmarks in this repo run on. Each value is tagged
`[verified YYYY-MM-DD]` (checked on the device) or `[unverified]` (expected,
not yet checked).

## Hardware

- NVIDIA Jetson Orin Nano 8GB Developer Kit; 8 GB memory shared by CPU and GPU;
  Ampere GPU (`sm_87`). `[verified 2026-11-25]`
- NVMe SSD storage. Model `[unverified]`.

## Software

| Item | Value | Status |
|---|---|---|
| JetPack | 7.2.x | `[verified 2026-11-25]` |
| L4T | R39.2.2 | `[verified 2026-11-25]` |
| CUDA | 13.2 (`nvcc` V13.2.86) | `[verified 2026-11-25]` |
| Ubuntu | 24.04 | `[unverified]` |
| TensorRT | 10.16.x | `[unverified]` |
| Python | 3.12 | `[unverified]` |
| Power mode | — | `[unverified]`; recorded per result |

## Pipeline components

Being rebuilt on JetPack 7. Choices carried over from the earlier JetPack 6 build:

| Stage | Component | Runs on |
|---|---|---|
| VAD | Silero VAD (ONNX Runtime) | CPU |
| ASR | Whisper `base.en` via WhisperTRT (TensorRT) | GPU |
| LLM | llama.cpp `llama-server`, Qwen3.5-4B Q4_K_M GGUF (Apache-2.0) | GPU |
| TTS | Piper (ONNX Runtime) | CPU |

Models are not stored in this repo; each benchmark result names the exact model
file and its source.
