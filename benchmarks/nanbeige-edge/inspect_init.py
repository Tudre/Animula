"""Inspect this port's paired8 metadata without CUDA or reading tensor payloads."""
import argparse
import json
import math
from pathlib import Path


def arena(config):
    sizes = {}
    for b in config["checkpoint_weight_bindings"]:
        name = b["engine_name"]
        if (name in sizes or "storage_alias_of" in b or b.get("destination", "input") != "input"
                or b.get("assemble") not in (None, "gptq_ffn_qweight", "cast_to_fp32")):
            raise ValueError(f"unsupported binding {name}")
        size = math.prod(b["shape"]) * {"F16": 2, "F32": 4, "I8": 1}[b["dtype"]]
        sizes[name] = (size + 255) // 256 * 256
    return sizes


def sidecar(path, expected):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= 1024 * 1024:
            raise ValueError("unexpected header length")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    if set(header) != expected:
        raise ValueError("unexpected sidecar tensors")
    offset = 0
    for tensor in sorted(header.values(), key=lambda t: t["data_offsets"]):
        start, end = tensor["data_offsets"]
        size = math.prod(tensor["shape"]) * {"F8_E4M3": 1, "F32": 4, "F16": 2}[tensor["dtype"]]
        if start != offset or end != start + size:
            raise ValueError("invalid sidecar offsets")
        offset = end
    if path.stat().st_size != 8 + length + offset:
        raise ValueError("sidecar size mismatch")
    return offset


def kv(config):
    builder = config["builder_config"]
    if (config["kv_cache_dtype"], builder["max_batch_size"], builder["max_kv_cache_capacity"],
            builder["max_kv_pool_pages"]) != ("fp16", 1, 512, 4):
        raise ValueError("expected the 512-position FP16 profile")
    return 2 * 2 * 512 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"]


def inspect(bundle):
    base, draft = (json.loads((bundle / f"{role}_config.json").read_text()) for role in ("base", "draft"))
    if (base["model"] != "nanbeige" or draft["dflash_config"]["version"] != 2
            or draft["dflash_config"]["selector_file"] != "dflash2_selector.safetensors"):
        raise ValueError("expected the Nanbeige DFlash2 bundle")
    b, d = arena(base), arena(draft)
    if "__embedding__" in b:
        raise ValueError("expected paired8 with external embedding")
    src = base["checkpoint_identity"]["sources"]["component"]
    dst = draft["checkpoint_identity"]["sources"]["target"]
    if src["files"] != dst["files"] or src["build_source"] != dst["build_source"]:
        raise ValueError("different target files")
    for key in ("lm_head.qweight", "lm_head.qzeros", "lm_head.scales"):
        left, right = src["tensors"][key], dst["tensors"][key]
        # The builder samples a subset of each component's tensors.
        if any(left[k] != right[k] for k in ("dtype", "shape", "bytes")) or (
                left["samples"] and right["samples"] and left["samples"] != right["samples"]):
            raise ValueError(f"target metadata mismatch for {key}")
    bindings = {x["engine_name"]: x for x in base["checkpoint_weight_bindings"]}
    repeated = {}
    for x in draft["checkpoint_weight_bindings"]:
        if x.get("checkpoint_source") == "target":
            name = x["engine_name"]
            if bindings.get(name) != {k: v for k, v in x.items() if k != "checkpoint_source"}:
                raise ValueError(f"target transform mismatch for {name}")
            repeated[name] = d[name]
    if set(repeated) != {"lm_head.qweight", "lm_head.scales"}:
        raise ValueError("unexpected shared source set")
    parts = dict(base_arena=sum(b.values()), draft_arena=sum(d.values()),
                 embedding=sidecar(bundle / "embedding.safetensors", {"embedding", "embedding_scale"}),
                 selector=sidecar(bundle / "dflash2_selector.safetensors",
                                  {"predecessor_codebook", "successor_codebook"}),
                 base_kv=kv(base), draft_kv=kv(draft))
    return {"bytes": parts, "subtotal_bytes": sum(parts.values()),
            "already_in_draft_arena_bytes": {**repeated, "fc.weight": d["fc.weight"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(json.dumps(inspect(parser.parse_args().bundle), indent=2))
