"""C04. Moment, step and asymptotic checks with complete accounting of variants."""
from common import BASE,Guard,save,read
from model import Model,Spec,make_rule
from quadrature import rule,moments
from upstream import START
import numpy as np

def compared(m,x):
    r,j=m.evaluate(x,True)
    return (r@r,j.T@r,j.T@j)
def check(step,target):
    return [np.linalg.norm(a-b) for a,b in zip(step,target)]
def scaling(q,nf,nw,z,scale_disp=False):
    spec=Spec(fn=4.5/z,field=20*z)
    scale=z*z if scale_disp else 1.
    full=Model(spec,rule(6,3,3,scale))
    approx=Model(spec,rule(q,nw,nf,scale))
    p=compared(full,START)
    y=compared(approx,START)
    return np.array(check(y,p))
def scores(m,ref,x):
    r,j=m.evaluate(x,True)
    f,g,H=compared(ref,x)
    step=np.linalg.lstsq(j,-r,rcond=None)[0]
    return dict(phi=r@r,ref=f,err_phi=(r@r)/f-1,err_Jtr=np.linalg.norm(j.T@r-g),
                err_JtJ=np.linalg.norm(j.T@j-H)/np.linalg.norm(H),
                one_step_exact=ref.phi(x+step))
def main():
    out=BASE/'data/C04'
    guard=Guard(out)
    m=Model()
    xopt=np.array(read(BASE/'data/C03/cert/min00.json')['certificate']['center'],dtype=float)
    rows=[]
    for i,(q,nwave,nfields) in enumerate([(3,3,3),(3,2,3),(3,2,2),(4,2,3),(5,2,3),(6,2,3),
                                  ('uniform',2,3),('isotropic',2,3),('fixed-angle',2,3),(6,3,3)]):
        r=rule(q,nwave,nfields)
        mm=Model(rule=r)
        d=min(q,3 if nfields<3 else q) if type(q)==int else 3
        err=max(abs(moments(r,d)-moments(make_rule(),d)))
        row=dict(degree=q,nwave=nwave,nfields=nfields,nrays=mm.n,max_moment_err=err,
                 start=scores(mm,m,np.array(START)),stationary=scores(mm,m,xopt))
        rows.append(row)
        print(q,nwave,nfields,mm.n,round(row['stationary']['one_step_exact'],5))
        guard.tick(i+1,13)
    scales=[]
    for q,nw,nf,disp in [(3,3,3,False),(3,2,3,True),(3,2,2,True),(4,3,3,False),(5,3,3,False)]:
        z=2.**(-np.arange(7)/2)
        err=np.array([scaling(q,nf,nw,v,disp) for v in z])
        slope=np.log2(np.maximum(err[:-1],1.e-40)/np.maximum(err[1:],1.e-40))*2
        scales.append(dict(degree=q,nw=nw,nf=nf,disp=disp,z=z,errors=err,slope=slope))
        print(q,nw,nf, np.round(slope[3],3))
    save(out/'study.json',dict(**guard.metadata,rows=rows,scaling=scales))
    guard.tick(13,13,True)
if __name__=='__main__':main()
