"""Generate pre-rendered retrieval requests, checking every native token ID."""

import json
import random
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "llm-decode"))
from kv_context import KEYS, SYSTEM, question, records

WORDS = ("stone cloud sand bread wind water light night sun sky wood star "
         "snow glass road bridge leaf bell rain lake green red blue rose").split()


def make(length, seed, step, check):
    ids = records(seed)
    rng = random.Random(seed + 1)
    filler = [" " + rng.choice(WORDS) for _ in range(length)]
    keys = KEYS[:]

    def render(n):
        parts = []
        start = 0
        for j, key in enumerate(keys):
            stop = (2*j + 1)*n // (2*len(keys))
            parts.extend(filler[start:stop])
            parts.append(f"\nStation {key} has identifier {ids[key]}.\n")
            start = stop
        parts.extend(filler[start:n])
        key = keys[(len(keys)//2 + 8*step) % len(keys)]
        doc = question("".join(parts), key)
        text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{doc}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return check(text), key

    while len(keys) > 1 and render(0)[0][1] > length - 4:
        keys = keys[1:-1]
    n = length - render(0)[0][1]
    for _ in range(10):
        if n < 0:
            break
        (prompt, count), key = render(n)
        if count == length:
            return prompt, dict(length=length, seed=seed, records=len(keys),
                                key=key, answer=ids[key])
        n += length - count
    raise ValueError(f"could not fit {length} tokens")


def generate(original, bundle, name, length, seed):
    hf = Tokenizer.from_file(original)
    with subprocess.Popen(["./count", bundle], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def check(text):
            prompt = text.replace("<|im_end|>\n<|im_start|>",
                                  "<|im_end|><0x0A><|im_start|>")
            print(json.dumps(prompt), file=proc.stdin, flush=True)
            for line in proc.stdout:
                if line.startswith("IDS "):
                    ids = json.loads(line[4:])
                    if ids != hf.encode(text, add_special_tokens=False).ids:
                        raise ValueError("prompt token mismatch")
                    return prompt, len(ids)
            raise RuntimeError("native tokenizer stopped")

        requests, answers = [], []
        for i in range(-1, 21):
            prompt, expected = make(length//2 if i < 0 else length,
                                    seed + 100 if i < 0 else seed, max(i, 0), check)
            requests.append(dict(messages=[dict(role="user", content=prompt)]))
            answers.append(expected)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("native tokenizer failed")
    data = dict(batch_size=1, temperature=0.0, top_k=1, max_generate_length=32,
                apply_chat_template=False, requests=requests)
    Path(name + ".in.json").write_text(json.dumps(data))
    Path(name + ".answers.json").write_text(json.dumps(answers))


if __name__ == "__main__":
    original, bundle, name, length, seed = sys.argv[1:]
    generate(original, bundle, name, int(length), int(seed))
