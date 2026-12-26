"""Inspect a pinned ZIP directory, or explicitly acquire and validate its registered member."""

import argparse
import json
from pathlib import Path
import sys

from .cache import cache_for
from .catalog import source_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--spool", type=Path, help="parent folder for compressed parts")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fetch", action="store_true", help="download ranges and run full preflight")
    modes.add_argument("--verify", action="store_true", help="preflight an existing spool offline")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--attempts", type=int, default=8)
    opt = parser.parse_args()
    try:
        result = source_info(opt.work)
        if opt.fetch or opt.verify:
            cache = cache_for(opt.work, opt.spool)
            state = cache.validate(download=opt.fetch, timeout=opt.timeout, attempts=opt.attempts,
                                   progress=True)
            result.update(phase=state["phase"], spool=str(cache.folder), validation={
                k: v for k, v in state["validation"].items()
                if k not in ("initial_sha256", "trajectory_sha256")})
        else:
            result["phase"] = "metadata_only"
        print(json.dumps(result, indent=2))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
