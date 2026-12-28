"""Compare the trajectories on equal starts and choose illustrative symmetric cases."""
from r2_extended import extend
extend()
from base import measure,names,save
from pathlib import Path
import json,csv,sys
import numpy as np


def summary(prefix):
    stem='r2shape'if prefix=='r2'else prefix
    group=[]
    checked=np.load('models/'+prefix+'measured.npz')
    modes=checked['modes'];data=checked['results']
    seeds=np.load('models/'+stem+'.npz')
    z,i=seeds['z'],seeds['i'];original=seeds['s']
    assert modes[0]=='fixed'and np.all(original==10)
    result=[]
    for mode,raw in zip(modes,data):
        q=np.load('models/'+prefix+str(mode)+'.npz')
        assert np.array_equal(q['i'],i)and np.array_equal(q['s'],original)
        y,v=raw.T
        physical=(v<1.e-7)&np.isfinite(y)&(y<10.)
        if mode=='fixed':baseline=physical;values=y
        for limit in [1.32,1.35,1.4,1.5,1.6,1.7,1.8,2.,3.,10.]:
            m=(y<limit)&physical
            r=(values<limit)&baseline
            add=int((m&~r).sum());lost=int((r&~m).sum())
            result.append(dict(group=stem,method=mode,starts=len(y),max_native_rms_um=limit,
                  fixed_pass=int(r.sum()),path_pass=int(m.sum()),retained=int((m&r).sum()),
                  extra=add,lost=lost,net=add-lost))
        print(stem,mode,[v['path_pass']for v in result[-10:]])
    return result


def contrast(prefix,label,mode='joint'):
    seed=np.load('models/'+prefix+'.npz')
    reference=np.load('models/'+prefix+'fixed.npz')
    other=np.load('models/'+prefix+mode+'.npz')
    data=np.load('models/'+prefix+'measured.npz')
    r=data['results'];k=list(data['modes']).index(mode)
    a,u=r[0].T;b,v=r[k].T
    i=seed['i'];assert np.all(seed['s']==10)
    za,zb=reference['z'],other['z']
    assert np.array_equal(reference['i'],i)and np.array_equal(other['i'],i)
    # Match focal length explicitly. The criterion is symmetric under interchange.
    shared=(a<3.)&(b<3.)&(u<1.e-7)&(v<1.e-7)&(abs(za[:,8]-zb[:,8])<2.e-6)
    pairs=[]
    for sign,suffix in [(1.,'win'),(-1.,'loss')]:
        mask=shared&(sign*(a-b)>.001)
        idx=np.flatnonzero(mask)
        print('candidates',suffix,len(idx))
        for j in idx[np.argsort(np.maximum(a[idx],b[idx]))]:
            x,y=za[j],zb[j];g=i[j]
            r1,v1,d1=measure(x,g,10,5,0.);r2,v2,d2=measure(y,g,10,5,0.)
            if max(v1,v2)>0. or sign*(r1-r2)<.001:continue
            if min(x[0],y[0])<=0.:continue
            print(suffix,j,r1,r2,*[names[l]for l in g])
            tags=[label+suffix+'a',label+suffix+'b']
            save(tags[0],x,g,10,k=5,eps=0.)
            save(tags[1],y,g,10,k=5,eps=0.)
            pairs.append(dict(outcome=suffix,reference=tags[0],other=tags[1],index=int(j),
                first=names[g[0]],second=names[g[1]],fixed_um=r1,path_um=r2,
                fixed_efl_mm=100.+x[8],path_efl_mm=100.+y[8],eligible_to_compare_count=len(idx)))
            break
    Path('runs/'+label+'_samples.json').write_text(json.dumps(dict(prefix=prefix,mode=mode,pairs=pairs),indent=2)+'\n')


def modes():
    rows=list(csv.DictReader(Path('runs/r2_parity.csv').open()))
    records=[]
    for tag in dict.fromkeys(r['name']for r in rows):
        m=np.array([float(r['variance_um2'])for r in rows if r['name']==tag]).reshape(6,3)
        norm=m.sum()
        records.append(dict(name=tag,variance_um2=norm,mean_um2=m[:,0].sum(),
            dispersion_um2=m[:,1].sum(),secondary_um2=m[:,2].sum(),
            removed_all_except_mean_pct=100.*m[:,1:].sum()/norm,retained_E0_E2_mean_pct=100.*m[:2,0].sum()/norm))
    for row in records:print(row)
    with Path('runs/r2_parity_summary.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)


if __name__=='__main__':
    if sys.argv[1]=='select':contrast(*sys.argv[2:])
    elif sys.argv[1]=='modes':modes()
    else:
        records=[v for prefix in sys.argv[1:]for v in summary(prefix)]
        with Path('runs/r2_trajectories.csv').open('w')as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
