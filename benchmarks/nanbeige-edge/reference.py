"""Small independent full-prefill reference for equal-length synthetic inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from convert import metadata, tensor, GROUP


def logsoftmax(x):
    centered = x - x.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def forward(folder, ids, steps, *, input_embeddings=None):
    file = folder / "model.safetensors"
    base, specs = metadata(file)

    def get(name):
        return tensor(file, base, specs[name])

    def project(x, name):
        words = get(name + ".qweight")
        scales = get(name + ".scales")
        if not np.all(get(name + ".qzeros") == 0x77777777):
            raise ValueError("expected symmetric GPTQ zero points")
        # Expand only a few output channels at a time, including the large head.
        y = np.empty((*x.shape[:-1], words.shape[1]), np.float32)
        shifts = np.arange(8, dtype=np.int32) * 4
        for j in range(0, words.shape[1], 2048):
            part = slice(j, j+2048)
            q = (words[:, None, part] >> shifts[None, :, None]) & 15
            w = q.reshape(-1, GROUP, q.shape[-1]).astype(np.float32)
            w -= 8
            w *= scales[:, None, part].astype(np.float32)
            y[..., part] = (x.reshape(-1, x.shape[-1]) @ w.reshape(x.shape[-1], -1)).reshape(y[..., part].shape)
        return y

    def norm(x, name):
        return x * get(name + ".weight") / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)

    batch, seq = ids.shape
    angle = np.outer(np.arange(seq), 120000000.0 ** (-np.arange(64)/64)).astype(np.float32)
    sin, cos = np.sin(angle), np.cos(angle)
    mask = np.triu(np.full((seq, seq), -np.inf, np.float32), k=1)

    def heads(x, n, rotate=True):
        x = x.reshape(batch, seq, n, 128).transpose(0, 2, 1, 3)
        if rotate:
            a, b = np.split(x, 2, axis=-1)
            x = np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1)
        return np.repeat(x, 48//n, axis=1)

    if input_embeddings is None:
        input_embeddings = get("model.embed_tokens.weight")[ids]
    if input_embeddings.shape != (*ids.shape, 3072):
        raise ValueError("expected one 3072-channel input embedding per token")
    x = input_embeddings.astype(np.float32)
    for loop in range(2):
        for layer in range(22):
            prefix = f"model.layers.{layer}."
            a = prefix + "self_attn."
            z = norm(x, prefix + "input_layernorm")
            q = heads(project(z, a+"q_proj"), 48)
            k = heads(project(z, a+"k_proj"), 8)
            v = heads(project(z, a+"v_proj"), 8, rotate=False)
            scores = (q @ k.swapaxes(-1, -2)) * (128**-0.5) + mask
            values = np.exp(logsoftmax(scores)) @ v
            x = x + project(values.transpose(0, 2, 1, 3).reshape(batch, seq, -1), a+"o_proj")
            z = norm(x, prefix+"post_attention_layernorm")
            m = prefix+"mlp."
            gate = project(z, m+"gate_proj")
            x = x + project((gate / (1 + np.exp(-gate))) * project(z, m+"up_proj"), m+"down_proj")
            if layer % 5 == 0:
                print("pass", loop+1, "block", layer, flush=True)
        x = norm(x, "model.norm")
    return logsoftmax(project(x[:, -steps:], "lm_head"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("responses", type=Path)
    args = p.parse_args()
    replies = json.loads(args.responses.read_text())["responses"]
    tokenizer = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
    ids = []
    steps = 8
    for r in replies:
        prompt = tokenizer.encode(r["formatted_complete_request"], add_special_tokens=False).ids
        emitted = [s[0]["token_id"] for s in r["logprobs"]]
        if (not prompt or len(emitted) != steps or any(len(s) < 10 for s in r["logprobs"])
                or emitted != tokenizer.encode(r["output_text"], add_special_tokens=False).ids):
            p.error("expected eight greedy tokens and top-ten logprobs per step")
        ids.append(prompt + emitted[:-1])
    if len(ids) != 2 or len(ids[0]) != len(ids[1]) or len(ids[0]) > 64:
        p.error("supply two short equal-length raw prompts")
    # Teacher forcing with a triangular mask compares the cached engine steps
    # against a full causal forward pass without a KV cache.
    scores = forward(args.folder, np.array(ids), steps)
    passed = True
    for i, (rows, reply) in enumerate(zip(scores, replies)):
        for step, row in enumerate(rows):
            ref = np.argsort(-row)[:10].tolist()
            actual = [t["token_id"] for t in reply["logprobs"][step][:10]]
            overlap = len(set(actual) & set(ref))
            print(i, step, "top1", ref[0] == actual[0], "overlap", overlap, "same order", ref == actual)
            passed &= ref[0] == actual[0] and overlap >= 8
    if not passed:
        raise SystemExit("token agreement gate failed")
