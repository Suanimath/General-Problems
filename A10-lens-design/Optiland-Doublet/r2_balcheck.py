"""Paired check of all spectral and numerical-aperture continuation paths."""
from r2_extended import extend
extend()
from base import measure,names
import numpy as np
from pathlib import Path
import json,sys,csv,time


def analyze(modes,source='r2shape',prefix='r2'):
    t=time.monotonic()
    assert modes[0]=='fixed'
    with np.load('models/'+source+'.npz')as q:
        y=q['z'];i=q['i'];s=q['s'];kind=q['style']
        assert np.all(s==10)
        pairs,group=np.unique(i,axis=0,return_inverse=True)
        group=group.ravel()
        props=q['counts'].sum(axis=0)
    raw=[];summaries=[];records=[]
    shared=None;groups=None
    for mode in modes:
        with np.load('models/'+prefix+mode+'.npz')as q:
            assert np.array_equal(q['i'],i) and np.array_equal(q['s'],s)
            if shared is None:shared=q['stages'];groups=q['branch']
            else:
                assert np.array_equal(shared,q['stages'])and np.array_equal(groups,q['branch'])
            assert shared[-1,3]==0
            z,c=q['z'],q['c']
        # More rings and directions than the final GPU step. No path controls.
        out=np.array([measure(z[j],i[j],s[j],3,.00005)[:2] for j in range(len(c))])
        val=out[:,0];vio=out[:,1]
        ok=(vio<1.e-7)&(val<10.)&np.isfinite(val)
        obs=np.where(ok,val,np.inf)
        r=int(np.argmin(obs))
        w,v,_=measure(z[r],i[r],s[r],5,.00005)
        raw.append(np.column_stack([val,vio]))
        score=dict(path=mode,count=len(z),accepted=int(ok.sum()),
           n_under_1_4=int((obs<1.4).sum()),n_under_1_32=int((obs<1.32).sum()),
           valid_q10_um=float(np.quantile(obs[ok],.1)),valid_median_um=float(np.median(obs[ok])),
           min_um=float(obs[r]),three_field_dense_um=float(w),dense_violation=float(v),
           first=names[i[r,0]],second=names[i[r,1]])
        if mode=='fixed':
            reference=obs;primary=ok
        else:
            mask=ok&primary
            n=int(mask.sum())
            gain=reference[mask]-obs[mask]
            meaningful=1.e-4
            wins=int((gain>meaningful).sum());losses=int((gain < -meaningful).sum())
            def bypair(values):
                best=np.full(len(pairs),np.inf)
                np.minimum.at(best,group,values)
                return best
            a,b=bypair(reference),bypair(obs)
            eligible=np.isfinite(a)&np.isfinite(b)
            delta=a[eligible]-b[eligible]
            score.update(paired=n,threshold_um=meaningful,
              materially_better=wins,materially_worse=losses,tied=n-wins-losses,
              extra_accepted=int((ok&~primary).sum()),lost=int((primary&~ok).sum()),
              median_gain_um=float(np.median(gain)),p10_p90_gain_um=np.quantile(gain,[.1,.9]).tolist(),
              pairs_valid_both=len(delta),pairs_better=int((delta>meaningful).sum()),
              pairs_worse=int((delta < -meaningful).sum()))
            for feature,x in [('seed_style',kind),('path_direction',groups)]:
                for k in np.unique(x):
                    select=x==k
                    q=mask&select
                    dif=reference[q]-obs[q]
                    records.append(dict(mode=mode,feature=feature,index=int(k),count=int(select.sum()),
                      matched=int(q.sum()),better=int((dif>meaningful).sum()),worse=int((dif < -meaningful).sum()),
                      rescued=int((select&ok&~primary).sum()),lost=int((select&~ok&primary).sum())))
        summaries.append(score)
        print(mode,score,"seconds",round(time.monotonic()-t,2))
    doc=dict(source=source,ordered_pairs=len(pairs),proposals=int(props[1]),admitted=int(props[2]),
             staged_seeds=int(props[3]),schedule=shared.tolist(),rows=summaries)
    Path('runs/'+prefix+'_continuation.json').write_text(json.dumps(doc,indent=2)+'\n')
    with Path('runs/'+prefix+'_continuation_groups.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    np.savez('models/'+prefix+'measured.npz',modes=modes,results=np.stack(raw),group=group,ordered_pairs=pairs)


if __name__=='__main__':analyze(sys.argv[1:])
