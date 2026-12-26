"""Inspect metadata (default), fetch compressed ranges only, or verify the local spool offline."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from .adapter import cache_for, source_info


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--spool", type=Path, help="parent directory for the isolated member cache")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--fetch", action="store_true", help="compressed bytes only, no decompression")
    actions.add_argument("--verify", action="store_true", help="offline preflight, no array output")
    p.add_argument("--rate-mib", type=float, default=8., help="payload limit in MiB/s, default 8")
    p.add_argument("--gap", type=float, default=1., help="minimum seconds between HTTP starts")
    p.add_argument("--attempts", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    opt = p.parse_args(argv)
    try:
        out = dict(source_info(opt.work), phase="metadata_only")
        if opt.fetch or opt.verify:
            store = cache_for(opt.work, opt.spool)
            out["spool"] = str(store.folder)
            if opt.fetch:
                state = store.fetch(rate_mib=opt.rate_mib, gap=opt.gap, attempts=opt.attempts,
                                    timeout=opt.timeout, progress=True)
                out.update(phase="downloaded", parts=len(state["parts"]), manifest_phase=state["phase"])
            else:
                result = store.validate()["validation"]
                out.update(phase="verified", validation={k: v for k, v in result.items()
                           if k not in ("trajectory_sha256", "initial_sha256")})
        print(json.dumps(out, indent=2, allow_nan=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
