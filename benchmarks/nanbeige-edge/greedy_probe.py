"""Check the eight greedy choices on the second synthetic prompt with INT4 input rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from convert import metadata, tensor
from reference import forward


def int4_rows(path, ids):
    """Read only requested rows. Round products to FP16 as in the native lookup."""
    offset, specs = metadata(path)
    codes = specs["nanbeige_int4_g128"]
    scales = specs["nanbeige_int4_scale"]
    if (codes["dtype"] != "U8" or codes["shape"] != [166144, 1536]
            or scales["dtype"] != "F16" or scales["shape"] != [166144, 24]
            or np.any(ids < 0) or np.any(ids >= 166144)):
        raise ValueError("unexpected INT4 embedding format or token ID")
    lo, hi = codes["data_offsets"]
    if lo < 0 or hi - lo != 166144 * 1536 or offset + hi > path.stat().st_size:
        raise ValueError("invalid code extent")
    packed = np.memmap(path, mode="r", offset=offset+lo, dtype=np.uint8, shape=(166144, 1536))[ids]
    factors = tensor(path, offset, scales)[ids]
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("invalid group scales")
    return unpack(packed, factors)


def unpack(packed, factors):
    codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(*factors.shape, 128)
    rows = (codes.astype(np.float32) - 8) * factors[..., None]
    return rows.astype(np.float16).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("standalone", type=Path, help="standalone INT4 smoke.json output with top-ten scores")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.bundle / "tokenizer.json"))
    request = json.loads(Path(__file__).with_name("smoke.json").read_text())["requests"][1]
    prompt = request["messages"][0]["content"]
    reply = json.loads(args.standalone.read_text())["responses"][1]
    if reply["formatted_complete_request"] != prompt:
        parser.error("expected the second raw smoke prompt")
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    emitted = tokenizer.encode(reply["output_text"], add_special_tokens=False).ids
    rows = reply["logprobs"]
    if (len(prefix) != 5 or len(emitted) != 8 or len(rows) != 8
            or any(len(row) < 2 or row[0]["token_id"] != token for token, row in zip(emitted, rows))):
        parser.error("expected eight standalone greedy picks with matching output and scores")
    ids = np.array([prefix + emitted[:-1]])
    inputs = int4_rows(args.bundle / "embedding.safetensors", ids)
    scores = forward(args.checkpoint, ids, len(emitted), input_embeddings=inputs)[0]
    for i, (row, logits) in enumerate(zip(rows, scores), start=1):
        first, second = np.argsort(-logits)[:2]
        print(f"step {i}  standalone {row[0]['token_id']} / {row[1]['token_id']} "
              f"gap {row[0]['logprob'] - row[1]['logprob']:.6f}  "
              f"reference {first} / {second} gap {logits[first] - logits[second]:.6f}")


if __name__ == "__main__":
    main()
