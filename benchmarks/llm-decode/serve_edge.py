"""Serve the already-built standalone port via Edge-LLM v0.12.1 on loopback."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from tensorrt_edgellm.server import cli
from tensorrt_edgellm.server.runtime import engine_build


def main(root):
    engine = root / "build1"
    checkpoint = root / "int4"
    cfg = json.loads((engine / "config.json").read_text())
    if (cfg["model"], cfg["spec_decode_type"], cfg["num_hidden_layers"],
            cfg["builder_config"]["max_kv_cache_capacity"]) != ("nanbeige", "none", 44, 2048):
        raise ValueError("expected the standalone 44-layer engine")
    if not (engine / "llm.engine").is_file() or (engine / "spec_base.engine").exists():
        raise ValueError("standalone engine missing or mixed with a spec bundle")
    # The stock server CLI takes a checkpoint and would rebuild on a cache
    # miss. Supply our verified bundle directly, keeping its serving path.
    bundle = engine_build.PreparedModel(bundle_dir=str(engine), model_dir=str(checkpoint))
    with patch.object(engine_build, "prepare_model", return_value=bundle):
        cli.main([str(checkpoint), "--host", "127.0.0.1", "--port", "8000",
                  "--served-model-name", "nanbeige", "--max-batch-size", "1",
                  "--max-input-len", "512", "--max-kv-cache-capacity", "2048"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
