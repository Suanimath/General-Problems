"""Paired warm solves for the single-layer gate on a known validation frame."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from propagate import Four,cp,compile_step,functions
from direct import fixture
from transfer import confirm
from law import Model,grid
from run_kf import lowpass,save,array_id
from development import validation
from device_io import build


def test(n,b,k,every,root):
    src="kf" if n==64 else "case1"
    if n==64:
        fields=[lowpass(validation(root,i),n) for i in range(100,100+6*b,6)]
    else:
        fields=[fixture(n,100+i) for i in range(b)]
    x=np.stack(fields)
    models=[Model("line",k,scheme="wide4",every=every,folded=z) for z in (False,True)]
    engines=[build(create=Four,src=src,n=n,p=p,batch=b) for p in models]
    rng=np.random.default_rng(261226+n+every)
    sample={}
    rows=[]
    for j in range(13):
        data=[]
        for z in rng.permutation(2):
            e,setup=engines[z]
            y,o,t=e.run(x,1)
            if np.any(o[:,5]) or np.any(o[:,4]!=k):
                raise ValueError("invalid timing trajectory")
            h=array_id(y)
            if h!=sample.setdefault(z,h):
                raise ArithmeticError("nondeterministic forecast")
            data.append(y)
            rows.append(dict(n=n,source="dev" if n==64 else "synthetic",batch=b,k=k,
                      every=every,rep=j,folded=bool(z),slot=len(data)-1,
                      input=array_id(x),output=h,**t,**setup,
                      transforms=b*models[z].fft_count(n,1)))
        rel=np.linalg.norm(data[1]-data[0])/np.linalg.norm(data[0])
        if rel>1.e-10:
            raise ArithmeticError(("forecast discrepancy",rel))
        for row in rows[-2:]:
            row["relative"]=rel
    for e,_ in engines:
        e.close()
    cp.get_default_memory_pool().free_all_blocks()
    return rows


def table(rows):
    for n in (64,128):
        for p in (1,4):
            sel=[r for r in rows if int(r["n"])==n and int(r["every"])==p]
            pairs=[]
            for j in range(13):
                a,b=sorted((r for r in sel if int(r["rep"])==j),key=lambda r:str(r["folded"]))
                if (str(a["folded"])!="False" or str(b["folded"])!="True"
                         or a["input"]!=b["input"] or max(float(a["relative"]),float(b["relative"]))>1.e-10):
                    raise ArithmeticError("invalid pair")
                pairs.append((a,b))
            def total(z,key):
                return sum(float(v[z][key]) for v in pairs)
            r=dict(n=n,every=p,repetitions=len(pairs),
                worst=max(float(e["relative"]) for e in sel))
            for key in ("wall_s","device_s","transforms"):
                r[key+"_full"]=total(0,key)
                r[key+"_edge"]=total(1,key)
                r[key+"_ratio"]=total(1,key)/total(0,key)
            x=np.array([[float(v[i]["wall_s"]) for i in range(2)] for v in pairs])
            idx=np.random.default_rng(251226).integers(0,len(pairs),(50000,len(pairs)))
            y=x[idx].sum(axis=1)
            r["lo"],r["hi"]=np.quantile(y[:,1]/y[:,0],[.025,.975])
            yield r


def main(root,out):
    confirm(root)
    functions()
    compile_step("wide4")
    rows=[]
    for n,b,k in ((64,39,144),(128,20,88)):
        for f in (1,4):
            rows.extend(test(n,b,k,f,root))
            print(n,f,flush=True)
    save(out/"fold_times.csv",rows)
    for r in table(rows):
        print(r["n"],r["every"],r["wall_s_ratio"],r["device_s_ratio"],r["worst"])
    save(out/"fold_summary.csv",list(table(rows)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
