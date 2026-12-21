"""Advise eviction of completed checkpoint reads in this isolated CLI only."""

import os
import sys
import time
from pathlib import Path


def advise(root, bundle, log):
    targets = [
        ("Prepared 355 model", root / "int4/model.safetensors"),
        ("Prepared 116 model", root / "draft4/model.safetensors"),
        ("DFlashDecoder initialized:", bundle / "dflash2_selector.safetensors"),
    ]
    with log.open() as stream:
        start = time.monotonic()
        while targets and time.monotonic() - start < 45:
            line = stream.readline()
            if not line:
                time.sleep(.02)
                continue
            if "guard stop" in line or "exit MiB" in line:
                break
            if targets[0][0] in line:
                _, path = targets.pop(0)
                with path.open("rb") as fd:
                    os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                print(path.name, round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    advise(*map(Path, sys.argv[1:]))
