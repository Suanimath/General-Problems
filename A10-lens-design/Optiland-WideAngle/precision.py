"""Profile the sampled pupil with the exact mechanical reserves of the 04 design."""
from spectral import pack
from polish import run,save,loss,prepare,report
import sys,os
import numpy as np


def profile(tag, output):
    task,x,u = pack(tag)
    task.gap, task.margin = .05, .003
    r,g,M = task.evaluate(u,8,10)
    print('loss',loss(r),'active',np.flatnonzero(g.v < 2e-7),'slack',g.v.min())
    assert g.v.min() > -3e-7
    # Directional derivative on the real constrained model. Only the refractive
    # index varies here. Physical catalog extinction is re-read after substitution.
    rng = np.random.default_rng(74391023)
    for _ in range(2):
        dx = np.r_[np.zeros(35),rng.standard_normal(24)]
        eps = 2e-6
        values = [task.evaluate(u + t*dx,8,10) for t in [eps,-eps]]
        for base,p,m in zip((r,g,M),*values):
            fd = (p.v - m.v)/(2*eps)
            rel = np.linalg.norm(fd-base.j@dx)/np.linalg.norm(fd)
            print('derivative relative error',rel)
            assert rel < .0006
    np.savez('models/'+output+'.npz',x=u,I=task.I,r=r.v,rj=r.j,g=g.v,gj=g.j)


def tune(parent, dst):
    task,x = prepare(parent, .05, .003)
    task.hold_nominal = True
    for n,m,it in [(6,7,20),(8,9,16),(10,12,10)]:
        x = run(task,x,n,m,it,23.522,3.8005)
        r,g,M = task.evaluate(x,n,m)
        save(dst,x[:33],task.I,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=.05)
    for n in (256,512):
        report(dst,n)


if __name__=='__main__':
    assert os.environ['WIDE_DISCRETE']=='256'
    {'profile':profile,'tune':tune}[sys.argv[1]](*sys.argv[2:])
