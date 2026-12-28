"""One-sided stationarity of the sampled OTF when one lag hits an integer.

This is a diagnostic only. Perturbed optics are used only to measure
one-sided derivatives; no change is made to the saved lens or the evaluator.
"""
from x4focal import *
from scipy.optimize import nnls,lsq_linear
from optical import wl

def analyze(src,dst,floor='.60'):
    assert dst.startswith('x4')
    job,x=chart(src,float(floor),[True]*8)
    job.split_cap=True
    z,I=load(src);y=merge(np.r_[z,x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    free=np.delete(np.arange(33),[6,job.zero])
    rows=[]
    for disk in (256,512):
        r,g,M=state(job,y,8,10,disk)
        idx=np.flatnonzero(g.v<2.e-7)
        A=g.j[idx][:,free]
        mag=np.linalg.norm(A,axis=1)
        assert min(mag)>1.e-10
        A=A/mag[:,None]
        def sample(dF):
            probe=y.copy();probe[21]+=dF/.02
            t,gr,_=job.evaluate(probe,8,10)
            q=job.chief[3,2,:,:]
            lag=(disk-1)*20.*wl[2]/abs(q[1,3]-q[2,3])
            return lag,val(t),.25*t.v@t.j[:,free]
        k,base,grad=sample(0.)
        assert abs(base-val(r))<1.e-10
        mu0,err=nnls(A.T,grad,maxiter=500)
        steps=[]
        for dF in (2.e-6,4.e-7,8.e-8):
            lo,_,l=sample(-dF);hi,_,u=sample(dF)
            # Extrapolate along each differentiable branch to first order.
            lo2,_,l2=sample(-2*dF);hi2,_,u2=sample(2*dF)
            l,u=2*l-l2,2*u-u2
            assert lo2<lo<hi<hi2
            delta=u-l;norm=np.linalg.norm(delta)
            if norm<1.e-11:
                eta=0.;err1=err
            else:
                B=np.column_stack([A.T,-delta/norm])
                out=lsq_linear(B,l,bounds=(np.zeros(len(idx)+1),np.r_[np.full(len(idx),np.inf),norm]),method='bvls',tol=1.e-14,max_iter=500)
                eta=float(out.x[-1]/norm)
                err1=float(np.linalg.norm(out.fun))
            steps.append(dict(df=dF,lag_minus=lo,lag_plus=hi,gradient_jump=float(norm),right_weight=eta,residual=err1,
                same_interval=bool(np.floor(lo)==np.floor(hi)),base_to_left=float(np.linalg.norm(grad-l)),base_to_right=float(np.linalg.norm(grad-u))))
        rows.append(dict(N=disk,lag=k,nearest_integer=int(np.round(k)),model=base,gradient_norm=float(np.linalg.norm(grad)),one_sided_residual=err,tests=steps))
        print(src,disk,k,err,steps[-1],flush=True)
    Path('runs/'+dst+'_lag.json').write_text(json.dumps(dict(source=src,field=30,wavelength_um=float(1000*wl[2]),orientation='T',method='Clarke two-gradient fit at the sampled-lag corner',rows=rows),indent=1)+'\n')
if __name__=='__main__':analyze(*sys.argv[1:])
