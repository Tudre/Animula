# Why the Nanbeige greedy outputs diverge

**Exploratory correctness check, 2026-12-20.** The paired target gave two
tokens the same maximum score. Edge-LLM's linear DFlash2 verifier picked
one of those maxima, while the standalone target had a small preference
for the other token. After resolving this tie differently, another
difference appeared at step eight. Keep the greedy equivalence gate.

## Hold the prefix fixed

We used the [INT4 on-demand build](INT4.md), the same converted checkpoint,
both loader changes, batch one, no CUDA graphs and unmodified greedy settings.
The standalone and speculative base are different TensorRT plans. The
following is a diagnostic for the second synthetic input in
[smoke.json](../smoke.json). Do not load the pair on a memory-constrained
board to repeat it.

The five prompt IDs are 363, 5463, 290, 4624 and 322. The first two output
IDs are 20150 and 152361. Decode the **whole** prefix to make the input
string and verify its tokenization before each test. Decoding just the
suffix can lose the leading space. Use three requests with 5, 6 and 7
input tokens, a three-token generation budget and ten log probabilities.
Compare step 3, 2 or 1 respectively after confirming the same seven IDs.

| Prompt length | Standalone log P(13) − log P(2359) | DFlash2 target difference | Picks, standalone / paired |
| ---: | ---: | ---: | --- |
| 5 | +0.031250 | 0 | 13 / 2359 |
| 6 | +0.015625 | 0 | 13 / 2359 |
| 7 | +0.046875 | +0.046875 | 13 / 13 |

Moving both tokens into prefill made the plans agree on this decision.
The gap also varies with prefill length in the standalone plan. This
isolates sensitivity to how the same prefix is evaluated. It does not
identify the first layer or kernel responsible for the numerical change.

## Verify the decision before sampling

At Edge-LLM v0.12.1 revision `23aa9e4`, linear greedy DFlash2 uses
`DFlashDecoder::runV2Acceptance` in `cpp/runtime/decoding/dflashV2Stages.cpp`.
The target has top-k one. In `cpp/sampler/sampling.cu`, `TopK_2::insert`
uses strict greater-than and `topk2MaxOpFunctor` picks the right operand on
equality. Reduction order can therefore determine which tied ID wins.

In an isolated, instrumented CLI we saved the selected IDs immediately
after `selectAllTopK` and ran `kernel::invokeRowwiseArgmax` on the same
FP32 rows before probability normalization. This second routine prefers
the lower ID on a tie. We required exact equality of the two raw scores
for every changed ID and used the second result for acceptance. With both
original eight-token requests, only one verification row changed. Row 1
of the first round on the second prompt gave **29.390625** for both
2359 and 13. This was the target's choice following one accepted draft.
The first prompt stayed unchanged. The second matched through step seven.
Repeating with top-ten reporting enabled reproduced both outputs.
A top-ten report can list a different tied token first. Check the emitted
IDs separately.

## Compare the same prefix with FP32 arithmetic

From the port directory, in the Edge-LLM Python environment, the following
reads the standalone top-ten output from the [on-demand check](INT4.md)
and runs the CPU reference with the exact INT4 input rows rounded to FP16.
Use an idle host with enough memory and the same memory protections as
for the original reference. This step needs neither TensorRT plan loaded.

```bash
free -h
OPENBLAS_NUM_THREADS=2 python3 greedy_probe.py "$OUT/int4" "$OUT/standalone4" "$OUT/demand4.json"
```

Teacher forcing uses the standalone prefix at every step. The FP32
calculation uses the same converted weights and a full causal forward pass.
It is independent of the cached TensorRT execution, and says nothing about
accuracy against the original BF16 model.

| Step | Standalone | Paired with lower-ID verification ties | FP32 reference |
| ---: | --- | --- | --- |
| 3 | 13 by 0.031250 | 13 on tie | 13 by 0.015633 |
| 8 | 2028 on tie | 2888 by 0.031250 | 2888 by 0.030327 |

Gaps are between the best two log probabilities. At step eight the paired
target strictly preferred 2888 and standalone tied it with 2028. A
lower-ID rule cannot reconcile a tie on only one side in general.
We left the sampler unchanged. Strict standalone parity would require
matching numerical execution or rechecking close decisions on the
standalone path. The two prompts cannot establish a safe margin threshold.
