#!/usr/bin/env python3
"""Stage the standalone compiled prismx-runtime binary into both SDK package trees."""

from __future__ import annotations

import argparse
import shutil
import stat
import sys
from pathlib import Path

MIN_BINARY_BYTES = 1_000_000


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Bundle prismx-runtime binary into Python and TypeScript SDK bin dirs.")
    parser.add_argument("--binary", required=True, help="Path to target/release/prismx-runtime(.exe)")
    parser.add_argument("--dest", nargs="+", required=True, help="Destination bin directories")
    args = parser.parse_args(argv)

    src = Path(args.binary).resolve()
    if not src.is_file():
        raise SystemExit(f"Runtime binary not found: {src}")
    size = src.stat().st_size
    if size < MIN_BINARY_BYTES:
        raise SystemExit(f"Runtime binary suspiciously small ({size} bytes < {MIN_BINARY_BYTES}): {src}")

    exe_name = "prismx-runtime.exe" if src.name.endswith(".exe") or sys.platform == "win32" else "prismx-runtime"
    for d in args.dest:
        dest_dir = Path(d).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / exe_name
        shutil.copy2(src, out)
        if sys.platform != "win32":
            out.chmod(out.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH | 0o755)
        print(f"Staged {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
