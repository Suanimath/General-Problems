"""Validate each short-listed F/C closure against a separate transfer evaluation."""
from r2_closure import paraxial,G,N,V,allpairs
import numpy as np
from pathlib import Path
import json


def verify():
    with np.load('models/r2frozen.npz')as q:
        z,i,s,c,x,h,k,t=[q[tag]for tag in ('z','i','s','c','coord','h','source','counts')]
    slope=z[:,3:6]*10.
    a,p,b,A,F=paraxial(np,G[i],slope[:,0],slope[:,2],slope[:,1],h[:,:4])
    B=A/F
    phi=F[:,0]/F[:,2]-1.;kap=B[:,0]/B[:,2]-1.
    E=np.column_stack([a[:,1]-x[:,0],p[:,1]*slope[:,0]-x[:,1],slope[:,1]/slope[:,0]-x[:,2],
           slope[:,2]/slope[:,0]-x[:,3],phi-x[:,4],kap-x[:,5]])
    maxerr=np.max(abs(E),axis=0)
    assert max(maxerr)<1.e-8
    assert np.max(abs(1./F[:,1]-(z[:,8]+100.)))<1.e-7
    assert np.max(abs(z[:,:3]*.01-h[:,:3]))<1.e-12
    assert np.all((V[i[:,0]]>V[i[:,1]])==(k>=100))
    assert len(allpairs())==1125750 and np.all(t[:,2]==1125750)
    rows=[dict(reverse=int(d[0]),code=int(d[1]),proposals=int(d[2]),
          geometry_pass=int(d[3]),coarse_below_250um=int(d[4]),best_proxy_um=float(d[5])if d[5]<1.e12 else None)
          for d in t]
    yes=k%100<10
    stats=dict(count=int(len(i)),unique_ordered=len(np.unique(i,axis=0)),
           geometry_tested=int(sum(t[:,2])),geometry_passed=int(sum(t[:,3])),
           screened_under_250um=int(sum(t[:,4])),max_abs_deviation=maxerr.tolist(),
           max_abs_efl_error_mm=float(np.max(abs(1./F[:,1]-100.-z[:,8]))),
           n_equal_power_and_bfd=int(yes.sum()),max_primary_focus_difference_mm=float(np.max(abs(B[yes,0]-B[yes,2]))),
           outside_direct_branch=int(np.sum(np.min(np.c_[a,b],axis=1)<=0.)),
           best_proxy_by_order_um=[float(c[(k>=100)==flag].min())for flag in (False,True)],
           cases=rows)
    print({j:t for j,t in stats.items()if j!='cases'})
    Path('runs/r2_finite_search.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':verify()
