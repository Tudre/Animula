# src

Pipeline code (VAD → ASR → LLM → TTS). Being rebuilt for JetPack 7; components
are listed in `docs/system-under-test.md`.

Sovereignty and safety rules for everything in here follow
`docs/methodology.md` (Principles 1–2): audio and reversible representations of
audio never leave the device, the default voice loop works 100% offline, and
any outbound escalation must pass through an independently enforced,
default-deny boundary scoped to destination, operation, permitted data fields,
and purpose.
