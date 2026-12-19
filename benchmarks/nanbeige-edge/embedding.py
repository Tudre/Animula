"""Move a runtime-only embedding binding to an FP8 E4M3 sidecar in a fresh copy."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from tensorrt_edgellm.builder.core import numpy_dtypes
from tensorrt_edgellm.builder.core.artifacts.tensors import save_safetensors

from convert import metadata, tensor


def export(checkpoint, engine, dest):
    config = "base_config.json" if (engine / "base_config.json").exists() else "config.json"
    cfg = json.loads((engine / config).read_text())
    bindings = cfg["checkpoint_weight_bindings"]
    entry, = [b for b in bindings if b["engine_name"] == "__embedding__"]
    if entry["embedding_scale"] != 1 or entry["checkpoint_keys"] != ["model.embed_tokens.weight"]:
        raise ValueError("expected the unscaled Nanbeige input table")
    path = checkpoint / "model.safetensors"
    base, specs = metadata(path)
    table = tensor(path, base, specs["model.embed_tokens.weight"])
    if table.dtype != np.float16 or list(table.shape) != entry["shape"]:
        raise ValueError("embedding metadata mismatch")
    maximum = max(np.abs(table[i:i+1024].astype(np.float32)).max()
                  for i in range(0, len(table), 1024))
    scale = np.array([[max(float(maximum), 1e-4) / 448.0]], np.float32)
    # The original values are FP16. Encode distinct bit patterns once.
    values = np.arange(65536, dtype=np.uint16).view(np.float16)
    lookup = numpy_dtypes.f32_to_fp8_e4m3_bytes(np.nan_to_num(values).astype(np.float32) / scale[0, 0])
    encoded = np.empty(table.shape, dtype=np.uint8)
    for i in range(0, len(table), 1024):
        encoded[i:i+1024] = lookup[table[i:i+1024].view(np.uint16)]
    shutil.copytree(engine, dest)
    save_safetensors(str(dest / "embedding.safetensors"),
                     {"embedding": encoded, "embedding_scale": scale}, {"embedding": "F8_E4M3"})
    bindings.remove(entry)
    (dest / config).write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "engine", "dest"):
        parser.add_argument(name, type=Path)
    export(**vars(parser.parse_args()))
