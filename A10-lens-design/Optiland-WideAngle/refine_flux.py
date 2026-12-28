"""Identical final grids and step caps for the physical transmission experiment."""
from polish import prepare, run, report, save, loss
from precheck import precheck, get
import sys, json
from pathlib import Path
import numpy as np


def refine(src, tag):
    task,x = prepare(src,.05,.003)
    for n,m,it in ((4,5,45),(6,7,39),(8,9,30)):
        x = run(task,x,n,m,it,23.522,3.8005,0)
    r,g,mt = task.evaluate(x,8,9)
    save(tag,x[:33],task.I,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=.05)
    data = report(tag,256)
    clear = {k: float(v) for k,v in precheck(get(tag,False),angles=np.arange(241)*.125).items()}
    print(tag, 'min margin',g.v.min(),'dense preview',clear,flush=True)
    return dict(start=src,tag=tag,score_estimate=data['score'][0],
        min_mean_bulk=float(np.min(data['absorption_only_transmission'])),
        average_bulk=float(np.mean(data['absorption_only_transmission'])),
        active_reserve=float(g.v.min()),preview=clear)


if __name__=='__main__':
    out = Path('runs/flux_refined_'+sys.argv[1]+'.json')
    result = []
    for number in sys.argv[2:]:
        src = 'mount2_2' if number=='ref' else 'flux_p'+number
        q = refine(src,'light'+number)
        result.append(q)
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('summary',q['tag'],q['score_estimate'],q['min_mean_bulk'],flush=True)
