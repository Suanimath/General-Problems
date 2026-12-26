"""Run the preceding benchmark harness unchanged, using this folder's model registry."""
import argparse
from pathlib import Path
import spec
import ledger


def ensure_ledger():
    if ledger.config is not spec.config or ledger.MAIN!=spec.MAIN:
        raise RuntimeError("incorrect benchmark or registry")


def main(mode,upstream,out,cache,resume=False):
    ensure_ledger()
    if mode=="tables":
        ledger.emit(out)
        return
    if upstream is None or cache is None:
        raise ValueError("missing files")
    if mode=="inputs":
        import inputs
        if inputs.config is not spec.config:
            raise RuntimeError("wrong input contract")
        inputs.prepare(upstream,out,cache)
    else:
        current=spec.read(out/"inputs.json")
        old=spec.read(spec.OLD/"results"/"inputs.json")
        if current["ids"]!=old["ids"]:
            raise ValueError("not the same fields as in the original campaign")
        if mode=="solver":
            import forecast
            import engine
            if (forecast.config is not spec.config or forecast.Engine is not engine.Engine
                    or Path(engine.__file__).parent!=spec.HERE):
                raise RuntimeError("wrong solver")
            forecast.main(upstream,out,cache,resume)
        elif mode=="score":
            import evaluate
            if evaluate.names is not spec.names:
                raise RuntimeError("wrong evaluator")
            evaluate.score(upstream,out,cache)
        else:
            raise ValueError(mode)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("inputs","solver","score","tables"))
    p.add_argument("out",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
