"""Stream the official BF16 target into symmetric INT4 with GPTQ storage."""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct

import numpy as np

GROUP = 128


def metadata(path):
    with path.open("rb") as file:
        n, = struct.unpack("<Q", file.read(8))
        if n > 100_000_000:
            raise ValueError("invalid safetensors header")
        header = json.loads(file.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def tensor(path, start, spec):
    dtype = {"BF16": "<u2", "F16": "<f2", "I32": "<i4", "F32": "<f4"}[spec["dtype"]]
    lo, hi = spec["data_offsets"]
    if hi - lo != math.prod(spec["shape"]) * np.dtype(dtype).itemsize:
        raise ValueError("tensor size mismatch")
    return np.memmap(path, mode="r", offset=start + lo, dtype=dtype, shape=tuple(spec["shape"]))


def fp32(x):
    if x.dtype == np.uint16:
        return (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32)


def pack(rows):
    """Round to nearest in each group, pack low nibble first along K."""
    groups = rows.reshape(len(rows), -1, GROUP)
    scale = np.maximum(np.max(np.abs(groups), axis=-1) / 7, 2**-24).astype(np.float16)
    codes = np.rint(groups / scale[..., None].astype(np.float32)).clip(-8, 7)
    codes = (codes + 8).astype(np.uint8).reshape(len(rows), -1)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return np.ascontiguousarray(packed).view("<i4").T, scale.T


def layouts(name, shape):
    if (len(shape) == 1 or name in ("model.embed_tokens.weight", "fc.weight")
            or name.startswith("candidate_selector.") or name.endswith(".base_kernel")):
        return {name: ("F16", shape)}
    if len(shape) != 2 or not name.endswith(".weight"):
        raise ValueError(name)
    n, k = shape
    if k % GROUP or n % 8:
        raise ValueError((name, shape))
    prefix = name.removesuffix("weight")
    return {prefix+"qweight": ("I32", (k//8, n)),
            prefix+"scales": ("F16", (k//GROUP, n)),
            prefix+"qzeros": ("I32", (k//GROUP, n//8))}


def create(path, specs):
    offset = 0
    header = {}
    for name, (dtype, shape) in specs.items():
        size = math.prod(shape) * {"F16": 2, "I32": 4}[dtype]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset+size])
        offset += size
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(data)))
        f.write(data)
        f.truncate(8 + len(data) + offset)
    return 8 + len(data), header


def convert(src, dest):
    cfg = json.loads((src / "config.json").read_text())
    draft = cfg["architectures"] == ["DFlash2DraftModel"]
    if draft:
        if (cfg["num_hidden_layers"], cfg["num_target_layers"], cfg["block_size"]) != (5, 44, 8):
            raise ValueError("expected Nanbeige4.3 DFlash2 draft")
    elif (cfg["model_type"], cfg["num_hidden_layers"], cfg["num_loops"],
            cfg["skip_loop_final_norm"]) != ("nanbeige", 22, 2, False):
        raise ValueError("expected the two-pass Nanbeige4.3-3B target")
    dest.mkdir(parents=True, exist_ok=False)
    inputs, specs = {}, {}
    for path in sorted(src.glob("*.safetensors")):
        start, header = metadata(path)
        for key, spec in header.items():
            if key in inputs or spec["dtype"] != "BF16":
                raise ValueError(key)
            inputs[key] = path, start, spec
            specs.update(layouts(key, spec["shape"]))
    expected = 81 if draft else 201
    if len(inputs) != expected:
        raise ValueError(f"expected {expected} tensors, found {len(inputs)}")
    out = dest / "weights.partial"
    base, header = create(out, specs)
    for i, (name, args) in enumerate(inputs.items()):
        x = tensor(*args)
        outputs = {}
        for key, (dtype, shape) in layouts(name, x.shape).items():
            outputs[key] = np.memmap(out, mode="r+", dtype="<f2" if dtype == "F16" else "<i4",
                                     offset=base+header[key]["data_offsets"][0], shape=tuple(shape))
        if name in outputs:
            for j in range(0, len(x), 1024):
                outputs[name][j:j+1024] = fp32(x[j:j+1024])
        else:
            q, s, z = outputs.values()
            z.fill(0x77777777)  # GPTQ stores zero point minus one.
            for j in range(0, len(x), 512):
                q[:, j:j+512], s[:, j:j+512] = pack(fp32(x[j:j+512]))
            del q, s, z
        del x, outputs
        if i % 10 == 0:
            print(i, name, flush=True)
    out.rename(dest / "model.safetensors")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "generation_config.json", "added_tokens.json", "chat_template.jinja"):
        if (src / name).exists():
            shutil.copyfile(src / name, dest / name)
    cfg.pop("auto_map", None)
    if draft:
        cfg["dflash_config"].update(block_size=cfg["block_size"], is_causal=True)
        cfg["dtype"] = "float16"
    else:
        cfg.update(num_physical_layers=22, num_hidden_layers=44, torch_dtype="float16")
    cfg["quantization_config"] = dict(quant_method="gptq", bits=4, sym=True,
                                      group_size=GROUP, desc_act=False, lm_head=not draft,
                                      meta=dict(quantizer="symmetric RTN, no calibration"))
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    convert(args.src, args.dest)
