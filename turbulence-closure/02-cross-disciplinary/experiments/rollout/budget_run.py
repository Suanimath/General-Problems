"""Secondary comparison at matched nominal transform work."""
import argparse
from math import log
from run import OUT, LES, initial, integrate, process_time, save_rows
from solver import Grid, Stepper
import numpy as np

COUNTS = {"bare": (5, 0), "visible": (10, 0), "ngm4": (18, 0),
          "ngm6": (25, 0), "ring0": (5, 14), "ring1": (5, 14), "band": (5, 14)}


def cost(name):
    a, b = COUNTS[name]
    return a + b*(200/192)**2*log(200)/log(192)


def schedule(name):
    return 10*int(2500/cost(name))


def interleaved(raw, methods, loops=8, blocks=10):
    grid = Grid(LES, backend="fftw")
    w0 = grid.project(raw)
    stats = []
    rng = np.random.default_rng(417)
    for block in range(blocks):
        for name in rng.permutation(methods):
            st = Stepper(grid, name, .0005)
            w = st.advance(w0)[0]
            t = process_time()
            for i in range(loops):
                w = st.advance(w)[0]
            elapsed = process_time()-t
            stats.append(dict(block=block, method=name, n=loops, ms_step=1000*elapsed/loops))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dns-dir", required=True)
    parser.add_argument("--method", nargs="+", default=list(COUNTS), choices=COUNTS)
    parser.add_argument("--tag", default="work")
    args = parser.parse_args()
    raw = initial(args.dns_dir)
    rows = []
    for method in args.method:
        steps = schedule(method)
        result = integrate(raw, method+"_"+args.tag, method, dt=.5/steps, end=.5)
        rows.append(dict(method=method, steps=steps, dt=.5/steps, fft_per_step=cost(method),
                         work=steps*cost(method), cpu=result["cpu"]))
    save_rows(OUT/(args.tag+"_cost.csv"), rows)
    save_rows(OUT/(args.tag+"_timings.csv"), interleaved(raw, args.method))
