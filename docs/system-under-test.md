# System under test

What the benchmarks in this repo run on. Each value is tagged
`[verified YYYY-MM-DD]` (checked on the device) or `[unverified]` (expected,
not yet checked).

## Hardware

- NVIDIA Jetson Orin Nano 8GB Developer Kit; 8 GB memory shared by CPU and GPU;
  Ampere GPU (`sm_87`). `[verified 2026-11-25]`
- NVMe SSD storage: KIOXIA KXG70ZNV512G, 512 GB. `[verified 2026-12-03]`

## Software

| Item | Value | Status |
|---|---|---|
| JetPack | 7.2.x | `[verified 2026-11-25]` |
| L4T | R39.2.2 | `[verified 2026-11-25]` |
| CUDA | 13.2 (`nvcc` V13.2.86) | `[verified 2026-11-25]` |
| Ubuntu | 24.04.5 LTS (`lsb_release -ds`) | `[verified 2026-12-03]` |
| Kernel | 6.8.12-1029-tegra (`uname -r`) | `[verified 2026-12-03]` |
| TensorRT | TBD (JetPack 7.2 release notes list 10.16.x; installed package under verification) | `[unverified]` |
| cuDNN | 9.20.0.46 (`libcudnn9-cuda-13`) | `[verified 2026-12-03]` |
| Docker & NVIDIA runtime | Docker 29.10.1 (`default-runtime: nvidia`), NVIDIA Container Toolkit 1.19.1 (`nvidia-ctk --version`) | `[verified 2026-12-03]` |
| Python | 3.12.3 (`python3 --version`) | `[verified 2026-12-03]` |
| Power mode | `MAXN_SUPER` (nvpmodel id 2; ids 0 and 1 are 15W and 25W) | `[verified 2026-12-03]` from `/var/lib/nvpmodel/status`; recorded per result |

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
