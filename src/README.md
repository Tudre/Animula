# src

Pipeline code (VAD → ASR → LLM → TTS). Being rebuilt for JetPack 7; components
are listed in `docs/system-under-test.md`.

Rule for everything in here: no code path may send audio, transcripts or user
data off the device.
