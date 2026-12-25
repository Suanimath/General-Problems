"""C12 descriptive summaries. Never condition pass rates on valid submissions."""
from collections import Counter
from common import read,save,BASE
from statistics11 import describe,med_ci
from physical import METHODS,folder
import numpy as np
keys=['mean_rms','worst_rms','mean_area','edge_area','min_gap','equivalent_f','relative_area',
      'rms_disagreement','area_disagreement','min_dz','min_det','aim_error']
def reasons(row):
    issues=[]
    if not row.get('ok'):
        if row.get('issue'):issues.append(row['issue'])
        if row.get('failures'):issues.append('ray failure')
        if not row.get('paraxial_ok',True):issues.append('paraxial')
        if any(not v['ok'] for v in row.get('cross',[])): issues.append('cross')
        if not row.get('geometric',{}).get('cap_ok',True):issues.append('caps')
    return issues
def describe_all(name,rows,rng):
    d={}
    for method in METHODS:
        r=[z['results'][method] for z in rows]
        keep=[x for x in r if x['ok']]
        cross=[y for x in r for y in x.get('cross',[]) if 'image' in y]
        invalid=[z['index'] for z,x in zip(rows,r) if not x['ok']]
        d[method]=dict(n=len(r),ok=len(keep),not_ok=invalid,reasons=Counter(j for x in r for j in reasons(x)),
            traces=sum(x.get('n_trace',0) for x in r),min100um=sum(x['min_gap']>=.1 for x in keep),
            crosses=len(cross),cross_failed=sum(not x['ok'] for v in r for x in v.get('cross',[])),
            cross_stats={k:describe([q[k] for q in cross]) for k in ['entry','image','stop','jacobian']},
            stats={k:describe([q[k] for q in keep]) for k in keys})
        if method=='ladder':continue
        pairs=[(z['results']['ladder'],x) for z,x in zip(rows,r) if z['results']['ladder']['ok'] and x['ok']]
        def stat(k):
            raw=np.array([a[k]-b[k] for a,b in pairs])
            rel=np.array([100*(a[k]/b[k]-1) for a,b in pairs])
            return dict(smaller=int((raw<0).sum()),difference=describe(raw),pct=describe(rel),
                       median_pct_interval=med_ci(rel,rng))
        d[method]['pairs']=dict(n=len(pairs),**{k:stat(k) for k in keys[:5]},
            jointly=sum(a['mean_rms']<b['mean_rms'] and a['worst_rms']<b['worst_rms'] and
                         a['mean_area']>=.995*b['mean_area'] and a['edge_area']>=.995*b['edge_area'] for a,b in pairs))
    return dict(methods=d,seconds=sum(z['seconds'] for z in rows))
def main():
    result={}
    for group,name in enumerate('AB'):
        r=[read(folder/f'group{group}-{i:02}.json') for i in range(64)]
        z=describe_all(name,r,np.random.default_rng([12120,group]));result[name]=z
        print(name)
        for k,v in z['methods'].items():
            p=v.get('pairs',{})
            print(k,v['ok'],v['min100um'],v['reasons'],p.get('n'),p.get('jointly'),
                  [round(p[j]['pct']['median'],4) for j in ['mean_rms','worst_rms','edge_area']] if p else None)
    save(folder/'summary.json',result)
if __name__=='__main__':main()
