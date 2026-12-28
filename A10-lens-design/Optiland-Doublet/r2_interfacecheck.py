"""Replay paraxial ratios of all retained interface/bootstrap starts."""
from r2_closure import G,V,paraxial
from pathlib import Path
import numpy as np
import json


def verify(tag,bond):
    q=np.load('models/'+tag+'.npz')
    i,z,s,x,h=[q[k]for k in ('i','z','s','coord','h')]
    counts=q['counts'].astype(float)
    # Rebuild c3 by solving for the stored focal length independently after
    # enforcing the physical contact c1=c2 in the cemented configuration.
    c=np.column_stack((z[:,:3]*.01,np.zeros(len(z))))
    T,g,U=(10*z[:,3:6]).T
    a,p,b,A,F=paraxial(np,G[i],T,U,g,c)
    c[:,3]=(F[:,1]-1./(100.+z[:,8]))/((G[i[:,1],1]-1.)*A[:,1])
    a,p,b,A,F=paraxial(np,G[i],T,U,g,c)
    B=A/F
    phi=F[:,0]/F[:,2]-1.
    kap=B[:,0]/B[:,2]-1.
    deriv=np.column_stack([a[:,1],p[:,1]*T,g/T,U/T,phi,kap])
    error=np.max(np.abs(deriv-x),axis=0)
    assert max(error)<4.e-9
    assert np.max(abs(c-h[:,:4]))<2.e-9
    low=V[i[:,0]]<V[i[:,1]]
    assert np.array_equal(low,p[:,1]<0.)
    if bond:
        assert np.all(g==0.) and np.all(c[:,1]==c[:,2])
        assert np.isin(s,[5,6,8,15,16]).all()
    else:
        assert (g>0.).all() and np.isin(s,[1,2,4]).all()
        stop=z[s==4,7]
        assert ((stop>0.)&(stop<1.)).all()
    exact=(x[:,4]==0.)&(x[:,5]==0.)
    j=int(exact.sum())
    fc=float(np.max(abs(B[exact,0]-B[exact,2])))if j else None
    assert fc is None or fc<2.e-8
    with np.load('models/'+tag+'fit_coarse.npz')as opt:
        assert np.array_equal(opt['i'],i) and np.array_equal(opt['s'],s)
    print('checked',tag,'coordinates',error,'exact',j,'FC',fc)
    return dict(source=tag,proposals=int(counts[:,2].sum()),pass_count=int(counts[:,3].sum()),
         ray_cut_pass=int(counts[:,4].sum()),starts=len(s),discrete_pairs=len(np.unique(i,axis=0)),
         slots={str(k):int((s==k).sum())for k in np.unique(s)},low_abbe_first=int(low.sum()),
         maximum_abs_coordinate_error=error.tolist(),maximum_abs_curvature_error=float(np.max(abs(c-h[:,:4]))),
         jointly_zero_ratio_seeds=j,maximum_zero_ratio_fc_mm=fc)


if __name__=='__main__':
    rows=[verify('r2bond',True),verify('r2mid',False)]
    Path('runs/r2_interfaces.json').write_text(json.dumps(rows,indent=2)+'\n')
