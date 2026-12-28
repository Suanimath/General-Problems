"""Full preserved-spectrum curve outside the Taylor centre. Directed intervals
on GPU for all physical pupil moments. No fixed sensor position is required."""
from pathlib import Path
import sys, json, time
import numpy as np
from r2_path import bracket,box,Interval
if 'prepare' in sys.argv:
    from r3_leaf import *
else:
    import cupy as cp
from duty import pace


def source():
    inc=Path('r3_box.cu').read_text().split('struct Camera')[0]
    raw=Path('r3_focal.cu').read_text()
    q=raw[:raw.index('struct FinalCap')]
    q=q[:q.index('DX I par()')]+'''DX I par(){return I(-1.,1.);}
'''+q[q.index('DX I full('):]
    w=raw[raw.index('DX void writejet'):raw.index('extern "C"')]
    reduction=raw[raw.index('    __shared__ double buf[44][64]'):]
    assert reduction.count('__global__')==0
    return inc+q+w+Path('r3_branch.cu').read_text()+'\n'+reduction


def domain():
    q,geom,f,u=rayconstraint()
    U,G,H,J,T,Y,E,B,Z,C=q
    # Use a larger outer interval than the two possible open/root cells.
    a=sp.Rational('0.39286383366');b=sp.Rational('0.41764335610')
    s=sp.Rational(52,1000)
    # z1*z2 >=0 required by non-TIR for the 3 degree chief ray.
    z=(C+s*(C+B*Y))*(C-s*(C+B*Y))
    l=sp.Rational('40.33')/sp.Rational(f)
    assert z.count_roots(a,l)==0 and z.eval(a)<0
    lo=Q(4033,100)-f*u;hi=Q(b)*f-f*u
    lb=bracket(lo).l;ub=bracket(hi).h
    assert lb<=float(lo)<0.<float(hi)<=ub
    rec=json.loads(Path('runs/r3leaf.json').read_text())
    assert rec['reference_u_mm']==float(f*u)
    assert rec['hessian'][0]>0. and rec['worst_endpoint'][0]>.00431
    e=rec['radius_mm']
    return np.array([[lb,-e],[e,ub]]),tensors(geom,f,u)


def floors(y):
    # Centre coefficients and a single second-order interval remainder. Lower
    # bound on min(A+2*d*B+d^2*C) in a box, using C lower and |B| upper.
    assert np.isfinite(y).all() and np.all(y[...,0]<=y[...,1])
    M=box(0.)
    for v in y.transpose(1,0,2,3,4):M=M+Interval(v[...,0],v[...,1])
    cells=np.linspace(-1.,1.,9)
    low=np.full(len(y),np.inf)
    for a,b in zip(cells,cells[1:]):
        x=Interval(a,b)
        R=M[:,:,0]+x*M[:,:,1]+x.square()*M[:,:,2]
        A,B,C=[R[:,j]for j in range(3)]
        mask=C.l>0.
        q=np.zeros(len(y))
        q[mask]=(2500.*(A[mask]-B[mask].square()/C[mask])/9.).l
        low=np.minimum(low,q)
    return np.maximum(0.,low)


def run():
    t0=time.monotonic()
    pack=np.load('runs/r3branch_inputs.npz')
    ranges=pack['ranges']
    tables=[pack['t'+str(i)] for i in range(4)]
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],ranges)
    coeff,gl,ang,nodes=map(cp.asarray,tables)
    mod=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    task=mod.get_function('fields')
    def compute(points):
        yy=[]
        for p in range(0,len(points),192):
            x=cp.asarray(np.ascontiguousarray(points[p:p+192]))
            out=cp.empty((len(x),3,3,3,2))
            pace(cp)
            task((3*len(x),),(64,),(coeff,gl,x,np.int32(len(x)),nodes,ang,out))
            yy.append(out.get())
        return floors(np.concatenate(yy))
    # Smoke checks against central Taylor enclosure and a regular interior box.
    cases=np.array([[0.,0.],[0.,1.e-8],[.0002,.0002],[.02,.02],[-.03,-.03]])
    trial=compute(cases)
    print('tests',trial)
    assert .0043005<trial[0]<.004300574 and trial[-1]>.00431 and trial[-2]>.00431
    cert=[];iters=[]
    coords=ranges.copy()
    for level in range(23):
        lower=compute(coords)
        hit=lower>.00431
        cert.append(np.column_stack((coords[hit],lower[hit])))
        coords=coords[~hit]
        iters.append([level,len(lower),int(hit.sum())])
        print('level',iters[-1],'alive',len(coords),'elapsed',round(time.monotonic()-t0,1))
        if not len(coords):break
        mid=coords.mean(axis=1)
        coords=np.vstack((np.column_stack((coords[:,0],mid)),np.column_stack((mid,coords[:,1]))))
        if len(coords)>16000:break
    covered=np.concatenate(cert)
    covered=covered[np.argsort(covered[:,0])]
    assert np.all(covered[:,2]>.00431)
    done=len(coords)==0
    if done:
        assert covered[0,0]==ranges[0,0] and covered[-1,1]==ranges[-1,1]
        breaks=np.where(covered[:-1,1]!=covered[1:,0])[0]
        assert len(breaks)==1 and covered[breaks[0],1]==ranges[0,1] and covered[breaks[0]+1,0]==ranges[1,0]
    overview=dict(complete=done,intervals=ranges.tolist(),tests=trial.tolist(),rounds=iters,
        certified=len(covered),minimum_lower=float(np.min(covered[:,2])),unsolved=len(coords),
        wall_seconds=time.monotonic()-t0)
    print(overview)
    np.savez_compressed('runs/r3branch.npz',certified=covered,unresolved=coords)
    Path('runs/r3branch.json').write_text(json.dumps(overview,indent=2)+'\n')


if __name__=='__main__':
    if 'prepare' in sys.argv:
        ranges,t=domain()
        np.savez_compressed('runs/r3branch_inputs.npz',ranges=ranges,**{'t'+str(i):v for i,v in enumerate(t)})
    else:run()
