import os
from pathlib import Path
import numpy as np,json
from scipy.stats import binomtest
stress=os.getenv('RUN')=='D03'
lo={'D02':101,'D03':201,'D05':301}[os.getenv('RUN','D02')]
out=Path(__file__).parent/'results'/os.getenv('RUN','D02')
pairs=[json.loads((out/f'{s}.json').read_text()) for s in range(lo,lo+30)]
replay=json.loads((out/'archive.replay.json').read_text())
assert len(replay)==61 and max(r['error'] for r in replay)<1e-8
def table(name,v):
    d=v[:,0]-v[:,1]
    print(name,'mean',v.mean(0),'median',np.median(v,0),'sd',v.std(0,ddof=1),'paired median',np.median(d))
    return d
j=np.array([r['loss'] for r in replay[1:]]).reshape(30,2)
d=table('J',j)
w,l=int((d>1e-7).sum()),int((d< -1e-7).sum())
ci=np.quantile(np.median(np.random.default_rng(11).choice(d,(10000,30)),1),[.025,.975])
print('win tie loss',w,30-w-l,l,'p',binomtest(w,w+l,.5,alternative='greater').pvalue,'CI',ci)
def metric(name,fn):
    return table(name,np.array([[fn(pair[k]) for k in '01'] for pair in pairs]))
metric('seconds',lambda r:r['seconds'])
metric('invalid',lambda r:sum(x.get('violation',-x.get('min_slack',0))>0 for x in r['history']))
metric('calls',lambda r:len(r['history']))
for m in ['100','200']:
    for k in ['mean_um','worst_um','mean_area']:
        metric(m+' '+k,lambda r:r['dense'][m][k])
    metric(m+' edge area',lambda r:r['dense'][m]['fields'][-1]['area'])
    metric(m+' max centroid err',lambda r:max(f['centroid_error_mm'] for f in r['dense'][m]['fields']))
    for k in ['mean_um','worst_um','mean_area']:
        print(m,k,'paired relative median',np.median([p['1']['dense'][m][k]/p['0']['dense'][m][k]-1 for p in pairs]))
for m in ['100','200']:
    valid=0
    for pair in pairs:
        b,a=(pair[k]['dense'][m] for k in '01')
        valid+=int(a['mean_um']<b['mean_um'] and a['worst_um']<b['worst_um'] and a['mean_area']>=.995*b['mean_area'])
    print(m,'joint wins',valid)
