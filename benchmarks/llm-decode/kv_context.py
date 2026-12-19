"""Deterministic synthetic records for the Q4 DFlash2 context sweep."""
import random
import re

import run

KEYS = ("amber apple bamboo beach birch bronze cherry coral cotton dawn eagle "
        "forest garden honey maple ocean olive pearl pine river willow").split()
SYSTEM = ("Read the archive and look up the requested station. Copy its full "
          "identifier exactly, including hyphens. Output only that identifier.")
LIMIT = 32
MIN_SWAP_MIB = 850
MIN_AVAILABLE_MIB = 512


def records(seed):
    rng = random.Random(seed)
    return {key: "-".join(str(rng.randrange(100, 1000)) for _ in range(4)) for key in KEYS}


def question(doc, key):
    return doc + f"\nWhich identifier belongs to station {key}?"


def build(post, size, seed):
    """Size the actual rendered chat, including control tokens and the question."""
    ids = records(seed)
    rng = random.Random(seed + 1)
    words = ("stone cloud sand bread wind water light night sun sky wood star "
             "snow glass road bridge leaf bell rain lake green red blue rose").split()
    filler = [" " + rng.choice(words) for _ in range(size)]
    lines = [f"\nStation {k} has identifier {v}.\n" for k, v in ids.items()]

    def document(n):
        parts = []
        start = 0
        for i, line in enumerate(lines):
            stop = (2 * i + 1) * n // (2 * len(lines))
            parts.extend(filler[start:stop])
            parts.append(line)
            start = stop
        parts.extend(filler[start:n])
        return "".join(parts)

    def count(doc):
        rendered = post("/apply-template", {
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": question(doc, KEYS[10])}],
            "chat_template_kwargs": {"enable_thinking": False},
        })["prompt"]
        return len(post("/tokenize", {"content": rendered, "add_special": False,
                                      "parse_special": True})["tokens"])

    n = size - LIMIT - 12
    for _ in range(8):
        doc = document(n)
        actual = count(doc)
        if size - LIMIT - 16 <= actual <= size - LIMIT - 8:
            return doc, ids
        n += size - LIMIT - 12 - actual
        if not 0 < n <= size:
            break
    raise ValueError("unable to size archive")


def half_check(rec, post, size, seed):
    doc, ids = build(post, size // 2, seed + 100)
    key = KEYS[10]
    reply = post("/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": question(doc, key)}],
        "temperature": 0, "max_tokens": LIMIT, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    c = reply["choices"][0]
    msg = c["message"]
    rec.write("retrieval", size=size // 2, tokens=reply["usage"]["prompt_tokens"],
              exact=c["finish_reason"] == "stop" and not msg.get("reasoning_content")
              and (msg.get("content") or "").strip() == ids[key])


def lookup(rec, url, i, archive, size, abort):
    doc, ids = archive
    # Start in the middle, then visit every other position once.
    key = KEYS[(10 + 8 * i) % len(KEYS)]
    parts = []

    def observe(text):
        if abort:
            raise RuntimeError(abort[0])
        rec.write("chunk", turn=i)
        parts.append(text)

    result = run.one_turn(rec, url, SYSTEM, question(doc, key), i, LIMIT,
                          observe=observe, cache_prompt=i != 0, timeout=180)
    t = result["timings"] or {}
    tokens = t.get("cache_n", 0) + t.get("prompt_n", 0)
    text = "".join(parts).strip()
    flags = []
    if text != ids[key]:
        flags.append("wrong_identifier")
    if result["finish_reason"] != "stop":
        flags.append(result["finish_reason"] or "no_stop")
    if result["has_reasoning"]:
        flags.append("reasoning")
    if re.search(r"(.{8,}?)\1{3,}", text):
        flags.append("loop")
    if not size * 0.98 <= tokens <= size - LIMIT:
        flags.append("incorrect_fill")
    if not t.get("draft_n"):
        flags.append("no_drafts")
    if i and t.get("cache_n", 0) < size * 0.95:
        flags.append("prefix_miss")
    if not i:
        rec.write("retrieval", size=size, tokens=tokens, exact=not flags)
    rec.write("terminal", turn=i, status="failed" if flags else "succeeded",
              reasons=flags, position=KEYS.index(key), prompt_tokens=tokens)
    return "prefix_miss" not in flags and "incorrect_fill" not in flags
