"""Validate one complete Edge-LLM run. Aborted launches cannot qualify."""

import json
import sys
from pathlib import Path


def score(name):
    def load(suffix):
        return json.loads(Path(name + suffix).read_text())

    expected = load(".answers.json")
    responses = load(".json")["responses"]
    profile = load(".prof.json")
    if len(expected) != 22 or len(responses) != len(expected):
        raise ValueError("incomplete run")
    if profile["prefill"]["pruned_tokens"] or profile["prefill"]["reused_tokens"]:
        raise ValueError("pruned prefill")
    length = expected[1]["length"]
    correct = []
    for i, (answer, reply) in enumerate(zip(expected, responses), 1):
        prefill = [x for x in profile["invocations"]
                   if x["request_id"] == i and x["parent_stage"] == "llm_prefill"
                   and x["stage"] == "forward/base"]
        proposals = sum(x["proposed_drafts"] for x in profile["acceptance"]
                        if x["request_id"] == i)
        size = length // 2 if i == 1 else length
        if (len(prefill) != 1 or prefill[0]["past_lengths"] != [0]
                or prefill[0]["query_tokens"] != size or answer["length"] != size
                or proposals <= 0):
            raise ValueError(f"invalid prefill or inactive DFlash2 at request {i}")
        correct.append(reply["finish_reason"] == "end-of-sequence"
                       and reply["output_text"].strip() == answer["answer"])
    print(name, length, "warmups", sum(correct[:2]), "/ 2, measured",
          sum(correct[2:]), "/ 20")
    return all(correct)


if __name__ == "__main__":
    sys.exit(0 if score(sys.argv[1]) else 1)
