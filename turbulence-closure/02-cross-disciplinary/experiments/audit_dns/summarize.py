"""Aggregate the frozen pointwise comparison and summarize paired circular resamples."""
import argparse
import csv
from pathlib import Path

import numpy as np

from blind import OUTPUT
from measure import write


MODELS = ("FDNS", "NGM2", "NGM4", "NGM6", "NGM8", "NGM10", "NGM12", "LL",
          "compact", "compact10", "tight", "patch", "patch9", "patch10", "band")
METRICS = ("cc_P", "cc_Z", "cc_tau12", "rel_P", "rel_Z", "resid_cc", "resid_rel",
           "mean_abs_P", "mae_P", "mean_abs_Z", "mae_Z", "sign_P", "sign_Z")
BOOTSTRAP = 50000
SEED = 260126


def load(root, file):
    with (root/file).open() as f:
        return list(csv.DictReader(f))


def read_cases(root):
    data = []
    for k in range(1,5):
        rows = load(root, f"Case{k}-test.csv")
        by_model = {model: [] for model in MODELS}
        for row in rows:
            model = row["model"]
            assert int(row["case"])==k and row["split"]=="test"
            assert len(by_model[model])==int(row["frame"])
            by_model[model].append(row)
        assert all(len(by_model[name])==20 for name in MODELS)
        assert all(len({model[i]["frame_sha256"] for model in by_model.values()})==1
                   for i in range(20))
        data.append(by_model)
    return data


def matrix(data, key):
    return np.array([[[float(row[key]) for row in case[model]] for model in MODELS]
                     for case in data]).transpose(0,2,1)


def summaries(data):
    cols = {k:matrix(data,k).mean(axis=1) for k in METRICS}
    for name in ["P", "Z", "Zcurl"]:
        x, y = matrix(data, name), matrix(data, name+"_ref")
        cols["avg_"+name] = x.mean(axis=1)
        cols["avg_ref_"+name] = y.mean(axis=1)
        cols["ratio_"+name] = x.sum(axis=1)/y.sum(axis=1)
        cols["mean_ratio_"+name] = (x/y).mean(axis=1)
        cols["abs_case_ratio_bias_"+name] = np.abs(cols["ratio_"+name]-1)
    by_case, summary = [], []
    for j, model in enumerate(MODELS):
        for k in range(4):
            by_case.append(dict(model=model,case=k+1,count=20,
                                **{col: value[k,j] for col, value in cols.items()}))
        row = dict(model=model, cases=4, frames=80)
        for col, value in cols.items():
            row[col] = value[:,j].mean()
        for key in ["cc_P", "ratio_P", "ratio_Z"]:
            row["sd_across_cases_"+key] = np.std(cols[key][:,j],ddof=0)
        summary.append(row)
    return by_case, summary


def resamples(values, block):
    """Independent starts across cases. Shared frame draws across all compared methods."""
    rng = np.random.default_rng(SEED)
    assert 20 % block == 0
    rolls = sum(np.roll(values, -j, axis=1) for j in range(block))
    result = np.zeros((BOOTSTRAP, values.shape[-1]))
    for base in range(0,BOOTSTRAP,1000):
        starts = rng.integers(0,20,(1000,4,20//block))
        for case in range(4):
            result[base:base+1000] += rolls[case,starts[:,case]].sum(axis=1)/80
    return result


def pairwise(data):
    values = matrix(data,"cc_P")
    for block in [4,1,2,5,10]:
        means = resamples(values, block)
        for model in ("band", "patch"):
            i = MODELS.index(model)
            for j, ref in enumerate(MODELS):
                if ref in ("FDNS", "NGM2", model):
                    continue
                differences = values[:,:,i]-values[:,:,j]
                deltas = differences.mean(axis=1)
                without = (deltas.sum()-deltas)/3
                samples = means[:,i]-means[:,j]
                low, high = np.quantile(samples,[.025,.975])
                yield dict(model=model, reference=ref, block=block, repeats=BOOTSTRAP,
                           seed=SEED, mean=deltas.mean(), p025=low, p975=high,
                           wins=int(np.sum(differences>0)), losses=int(np.sum(differences<0)),
                           ties=int(np.sum(differences==0)), min_frame=differences.min(),
                           max_frame=differences.max(), without_min=without.min(),
                           without_max=without.max(),
                           **{f"case_{k+1}": d for k,d in enumerate(deltas)})


def validation(root, data, by_case):
    hashes = set()
    for k in range(1,5):
        for row in data[k-1]["FDNS"]:
            assert row["frame_sha256"] not in hashes
            hashes.add(row["frame_sha256"])
        parameters = load(root, f"Case{k}-test-coefficients.csv")
        assert len(parameters)==20
        for r in parameters:
            assert 0<=float(r["mu"])<=.75 and float(r["nu"])>=0
            assert float(r["Z_after"])<1.e-10 and float(r["cone_after"])<1.e-10
    direct = load(root,"by_case.csv")
    assert len(direct)==len(by_case)==4*len(MODELS)
    for row in by_case:
        raw = next(entry for entry in direct if entry["model"]==row["model"] and
                   int(entry["case"])==row["case"])
        for key in ("cc_P", "rel_P", "cc_Z", "ratio_P", "mean_ratio_P", "ratio_Z"):
            np.testing.assert_allclose(float(raw[key]), row[key], rtol=1e-14, atol=1e-15)
        for key in METRICS:
            if (row["model"],key) not in {("NGM2","cc_P"), ("NGM2","sign_P"),("LL","resid_cc")}:
                assert np.isfinite(row[key])
    print(f"{len(hashes)} unique test frame hashes. Two aggregators agree.")


def summarize(root):
    data = read_cases(root)
    by_case, summary = summaries(data)
    validation(root,data,by_case)
    write(root/"frames.csv", [case[name][i] for case in data for i in range(20) for name in MODELS])
    write(root/"coefficients.csv", [r for k in range(1,5) for r in load(root,f"Case{k}-test-coefficients.csv")])
    write(root/"metrics_per_case.csv",by_case)
    write(root/"overall.csv",summary)
    write(root/"paired.csv",list(pairwise(data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUTPUT)
    summarize(p.parse_args().out)
