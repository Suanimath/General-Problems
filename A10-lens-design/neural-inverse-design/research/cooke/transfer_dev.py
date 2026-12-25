"""C19. Physical transfer development, restricted to the 112 C09 specifications."""
import numpy as np
from scipy.special import roots_jacobi
from scipy.optimize import minimize
from time import perf_counter
from functools import lru_cache
from common import BASE,read,save,Guard
from shape import Spec,Profile,lin,separate,joint
from model import Model
from intervals import grad
from audit import fd
from frontier import track
from geometry import clearance
from upstream import make,check,residual
from dataclasses import asdict

path=BASE/'data/C19'
def radau(n,m):
    s=np.r_[(roots_jacobi(n-1,1,0)[0]+1)/2,1.]
    v=np.linalg.solve(np.vander(s,n,increasing=True).T,1/np.arange(1,n+1))
    a=np.pi*(np.arange(m)+.5)/m
    grid=np.array([[np.sqrt(b)*np.sin(t),np.sqrt(b)*np.cos(t),w/m,0.] for b,w in zip(s,v) for t in a])
    grid[-m:,3]=1./m
    return grid

@lru_cache(maxsize=8)
def rules():
    from asymmetric import grid
    return dict(a57=grid(5,4),a59=grid(5,5),a79=grid(7,5),a711=grid(7,6),a911=grid(9,6),j5=joint(5),r3=radau(3,3),p3=separate(3),j7=joint(7),p34=separate(3,4,4),
           p43=separate(4,3,4),r4=radau(4,4),p4=separate(4),j9=joint(9),
           r5=radau(5,5),p5=separate(5),dense=separate(11,20,20))

def develop():
    check()
    guard=Guard(path)
    field=np.linspace(0.,1.,11)
    jobs=read(BASE/'data/C09/tasks.json')
    studies=[]
    for j,task in enumerate(jobs):
        spec=Spec(**task['spec'])
        x=np.array(task['ref']['x'])
        row=dict(i=task['i'])
        try:
            p=Profile(x,spec)
            v,g=p.sweep(field,rules()['dense'],True,True)
            m=Model(spec);H=fd(lambda w:grad(m,w),x,1.e-7)
            T=np.linalg.inv(np.linalg.cholesky((H+H.T)/2).T)*np.sqrt(2*.001*m.phi(x))
            row.update(accepted=True,scores={})
            for tag,rule in rules().items():
                y,d=p.sweep(field,rule,True,True)
                def metric(d,g):return np.linalg.norm(d-g,axis=-1)/np.maximum(1.e-12,np.linalg.norm(g,axis=-1))
                err=metric(d,g)
                em=metric(d@T,g@T)
                row['scores'][tag]=dict(rays=len(rule),rms_rel_max=max(abs(y[:,0]/v[:,0]-1.)),
                      grad_R_max=max(err[:,0]),grad_A_max=max(err[:,1]),
                      grad_metric_R_max=max(em[:,0]),grad_metric_A_max=max(em[:,1]),
                      grad_metric_R_med=np.median(em[:,0]),grad_metric_A_med=np.median(em[:,1]))
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
            row.update(accepted=False,reason=str(e))
        studies.append(row)
        guard.tick(j+1,len(jobs))
    save(path/'extended.json',studies)
    val=[r for r in studies if r.get('accepted')]
    print('accepted',len(val))
    for name in rules():
        print(name,*(f"{np.median([s['scores'][name][key] for s in val]):.3g}"
              for key in ('rms_rel_max','grad_R_max','grad_metric_R_max','grad_metric_A_max','grad_metric_R_med')))
if __name__=='__main__':develop()
