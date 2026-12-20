"""Export a packed Nanbeige input table for the optional Edge-LLM INT4 lookup."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from tensorrt_edgellm.builder.core.artifacts.tensors import save_safetensors

from convert import GROUP, metadata, pack, tensor

SHAPE = (166144, 3072)
KEY = "model.embed_tokens.weight"


def quantize(table):
    """Store adjacent channels low nibble first, with one FP16 scale per 128."""
    rows, width = table.shape
    if table.dtype != np.float16 or width % GROUP or GROUP != 128:
        raise ValueError("expected FP16 rows with complete groups of 128")
    packed = np.empty((rows, width // 2), dtype=np.uint8)
    scales = np.empty((rows, width // GROUP), dtype=np.float16)
    for start in range(0, rows, 512):
        block = slice(start, start + 512)
        x = table[block].astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite embedding")
        words, factors = pack(x)
        packed[block] = words.T.view(np.uint8)
        scales[block] = factors.T
    return {"nanbeige_int4_g128": packed, "nanbeige_int4_scale": scales}


def export(checkpoint, engine, dest):
    config = "base_config.json" if (engine / "base_config.json").exists() else "config.json"
    cfg = json.loads((engine / config).read_text())
    bindings = cfg["checkpoint_weight_bindings"]
    entry, = [b for b in bindings if b["engine_name"] == "__embedding__"]
    if (entry["embedding_scale"] != 1 or entry["checkpoint_keys"] != [KEY]
            or entry["shape"] != list(SHAPE) or entry["dtype"] != "F16"):
        raise ValueError("expected the unscaled Nanbeige FP16 embedding binding")
    path = checkpoint / "model.safetensors"
    base, specs = metadata(path)
    table = tensor(path, base, specs[KEY])
    if table.shape != SHAPE or (engine / "embedding.safetensors").exists():
        raise ValueError("use the original engine and matching checkpoint")
    data = quantize(table)
    shutil.copytree(engine, dest)
    save_safetensors(str(dest / "embedding.safetensors"), data)
    bindings.remove(entry)
    (dest / config).write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "engine", "dest"):
        parser.add_argument(name, type=Path)
    export(**vars(parser.parse_args()))
