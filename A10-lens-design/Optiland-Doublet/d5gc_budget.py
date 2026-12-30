"""Independent focal-energy decomposition from a judged prescription.

Two-plane Cartesian traces provide slopes. Per-direction and per-colour
focal shifts are projections only. The submitted image plane is always
the one used in totals, with one centroid shared by the three colours.
"""
from pathlib import Path
import json, hashlib, sys, time
import numpy as np
import audit

FIELDS=(0.,1.5,3.)
KEYS=['d5_bestApex','r3fit90103','r3fit90105','r3fit90172']
def decomposition(x,V,w):
    # x, V [field,colour,axis,pixel] in mm and mm/mm.
    cent=x@w
    field=cent.mean(axis=1,keepdims=True)
    D=x-cent[...,None]; U=V-(V@w)[...,None]
    a=(U*U)@w;b=(D*U)@w
    assert np.all(a>0.)
    Z=((D*D)@w).sum((1,2));T=(b*b/a).sum((1,2))
    L=((b.sum(2)**2)/a.sum(2)).sum(1)
    H=b.sum((1,2))**2/a.sum((1,2))
    chrom=((cent-field)**2).sum((1,2))
    terms=np.stack([Z-T,T-L,L-H,H,chrom],axis=1)*(1e6/3)
    total=terms.sum(0);G=total[[0,1,3]].sum();C=total[[2,4]].sum()
    orig=(((x-field[...,None])**2)@w).sum()*1e6/3
    assert abs(orig-G-C)<1.e-10*max(orig,1.)
    shifts=-b/a*1e3
    return dict(G=G,C=C,score=orig/1200,parts_um2=terms.tolist(),sum_um2=total.tolist(),
                focal_shift_um=shifts.tolist(),focal_gap_um=(shifts[...,0]-shifts[...,1]).tolist(),
                centroid_offsets_um=((cent-field)*1e3).tolist(),direct=orig)
def study(key,n=16,m=64,step=1.):
    file=Path('models/'+key+'.report.json')
    rpt=json.loads(file.read_bytes())
    assert rpt['official']and rpt['eligible']
    sys=audit.System(rpt);pu,w=audit.pupil(n,m)
    def values():
        return np.array([[sys.trace(theta,k,pu)[0]for k in range(3)]for theta in FIELDS])
    x=values()
    sys.z[-1]+=step
    v=(values()-x)/step
    q=decomposition(x,v,w)
    assert abs(q['score']-rpt['score'])<2.e-9
    return dict(key=key,shape=[n,m],step=step,digest=hashlib.sha256(file.read_bytes()).hexdigest(),
          locked=rpt['score'],delta=q['score']-rpt['score'],**q)
def report(tag='d5gc_split',full='0'):
    keys=KEYS
    if int(full):keys=keys[:1]+sorted(p.name[:-len('.report.json')]for p in Path('models').glob('r3fit90*.report.json'))
    ref=study('d5_bestApex')['locked']*1200
    entries=[];clock=time.monotonic()
    for j,k in enumerate(keys):
        row=study(k)
        if k in KEYS:
            dense=study(k,32,128,-.75)
            row['dense']=dense
            row['component_error']=max(abs(np.array(row['sum_um2'])-dense['sum_um2']))
            assert row['component_error']<3.e-7
            print(k,row['locked'],row['G'],row['C'],row['component_error'],row['focal_gap_um'][-1],flush=True)
        row['C_if_same_G']=ref-row['G']
        row['fraction_C_to_close']=(row['C']-row['C_if_same_G'])/row['C']
        cfg=json.loads(Path('models/'+k+'.json').read_bytes())
        row['ids']=cfg['ids'];row['slot']=cfg['slot']
        entries.append(row)
    lower={tuple(p['ids']) for p in entries[1:]if p['G']<entries[0]['G']}
    info=dict(reference=ref,count=len(entries),below_G=len(lower),entries=entries,elapsed=time.monotonic()-clock)
    print(tag,info['count'],len(lower),info['elapsed'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':report(*sys.argv[1:])
