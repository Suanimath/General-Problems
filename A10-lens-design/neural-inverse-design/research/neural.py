import time,json
from pathlib import Path
from guard import check
import protolens
out=Path(__file__).parent/'results/P01'
out.mkdir(exist_ok=True)
check(out,0,1,0)
t=time.perf_counter()
cs=protolens.design(2.8,20.,50.,n=8,effort='fast',seed=1,device='cpu')
dt=time.perf_counter()-t
check(out,1,1,dt)
rows=[dict(metrics=c.metrics,glasses=c.glasses) for c in cs]
(out/'summary.json').write_text(json.dumps(rows,indent=2,default=str))
print(len(rows),dt,rows[0] if rows else None)
for i,c in enumerate(cs):
    (out/f'{i}.json').write_text(json.dumps(c.optic.to_dict(),default=str))
