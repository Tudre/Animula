"""Create a disposable bundle for pre-rendered special-token-first prompts only."""

import re
import sys
from pathlib import Path


def align(source, dest):
    source = source.resolve()
    text, changes = re.subn(r'"prepend_scheme":\s*"first"', '"prepend_scheme": "never"',
                            (source / "tokenizer.json").read_text())
    if changes != 1:
        raise ValueError("unexpected Metaspace tokenizer configuration")
    dest.mkdir()
    for entry in source.iterdir():
        if entry.name != "tokenizer.json":
            (dest / entry.name).symlink_to(entry)
    (dest / "tokenizer.json").write_text(text)


if __name__ == "__main__":
    align(*map(Path, sys.argv[1:]))
