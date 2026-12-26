"""Invoke the original evaluator and timers with a spectral Exponax peer."""
import argparse
from pathlib import Path
import spec
from mosaic2.run import main as run_round


def main(mode,upstream,out,cache,resume=False):
    if mode!="solver":
        return run_round(mode,upstream,out,cache,resume)
    import engine
    import forecast
    native=forecast.Mosaic
    def attach(folder):
        api=native(folder)
        engine.Peer.native=api
        return api
    try:
        forecast.Mosaic=attach
        return run_round(mode,upstream,out,cache,resume)
    finally:
        forecast.Mosaic=native
        engine.Peer.native=None


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("inputs","solver","score","tables"))
    p.add_argument("out",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
