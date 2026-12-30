"""Run the independent pilot and one or more GPU searches under a single outer guard."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import cupy as cp
from o6host import pulse
from r6gpu import pilot
import r6gpu_search
import r6gpu_shell


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='r6gpu_batched')
    p.add_argument('--pairs', type=int, default=16)
    p.add_argument('--keep', type=int, default=2)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--polish', type=int, default=32)
    p.add_argument('--with-shell', action='store_true')
    p.add_argument('--with-slide', action='store_true')
    p.add_argument('--shell-steps', type=int, default=18)
    args = p.parse_args()
    if not (1 <= args.keep <= args.pairs <= 48):
        p.error('require 1 <= keep <= pairs <= 48')
    if not args.tag.startswith('r6gpu') or Path(args.tag).name != args.tag:
        p.error('use an r6gpu-prefixed run tag')

    def dest(suffix):
        path = Path('runs') / (args.tag + '_' + suffix + '.json')
        if path.exists():
            raise FileExistsError(path)
        return str(path)

    pilot(SimpleNamespace(out=dest('pilot')))
    pulse()
    cp.get_default_memory_pool().free_all_blocks()
    opts = dict(pairs=args.pairs, keep=args.keep, polish=args.polish, trials=3, offset=0)
    r6gpu_search.run(SimpleNamespace(**opts, stop=5, steps=args.steps, verify=True,
                                     seed=72493, amp=.11, out=dest('direct')))
    for label, include, slide in [('shell', args.with_shell, False),
                                  ('slide', args.with_slide, True)]:
        if include:
            pulse()
            cp.get_default_memory_pool().free_all_blocks()
            r6gpu_shell.run(SimpleNamespace(**opts, left=3, steps=args.shell_steps,
                                            seed=17623, slide=slide, out=dest(label)))


if __name__ == '__main__':
    main()
