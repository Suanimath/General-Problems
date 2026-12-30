"""Seventh-degree recovery and throughput-matched local continuation."""
from d5gc_coupled import *
import d5gc_aim as single

def color_aim(t,params,slot,mode,seed):
    p,q,A,D=params;K=pivot(*params);L=np.broadcast_to(t['L'],(len(p),2,3))
    rng=np.random.default_rng(seed);_,_,b,u,a,v,e,k=K
    # Parameterize a shifted entrance conjugate of the physical gap stop.
    x0=(1./t['frame'][2]-t['frame'][0]*t['X']-a)/p
    f=rng.uniform(0.,1.,len(p));scale=np.array([.005,.032,.1,.5])[np.arange(len(p))%4]
    tau=-x0+t['g']*f+scale*rng.normal(size=len(p))
    J,T,z0,w0=targets(t,mode)
    with np.errstate(all='ignore'):
        Q=coupled(K,L,A,slot,tau,J,T,z0,w0)
        i,j,x,y,angle=inverse(Q);count=len(i)
        filt=(A[i]>.45)&(A[i]<3.5)&(x+y>0.)&(e[i]-b[i]*x>0.)&(k[i]-u[i]*y>0.)
        if slot==4:filt&=(x+tau[i]>=0.)&(y-tau[i]>=0.)
        i=i[filt];x=x[filt];y=y[filt];j=j[filt];angle=angle[filt]
        R=tuple(c[i]for c in K)
        z,c4,Md,fc,rows=physical_rows(R,x,y,L[i],100.99999,A[i])
        Z,U,hd,h0=coordinates(R,x,y,L[i],A[i],slot,J,tau[i])
        V,W,_,h1=coordinates(R,x,y,L[i],A[i],slot,T,tau[i])
        err=np.maximum(abs(Z-V-z0),abs(U-W-w0))
        fidelity=np.max(abs(np.array(Md)-np.array([A[i],1.-A[i]*D[i],0.*A[i]-1.,D[i]])),axis=0)
        if slot==4:z[:,7]=(x+tau[i])/(x+y)
        ok=(err<1.e-7)&(fidelity<1.e-7)&np.all(np.isfinite(z),1)&np.isfinite(angle)&(abs(fc)<3.)
        ok&=(np.max(abs(z[:,:3]),1)<20.)&(abs(c4)<22.)&(np.min(z[:,[3,5]],1)>=.2)
        ok&=(np.max(z[:,3:6],1)<50.)&(hd>.03)&(h0>.03)&(h1>.03)
        ii=np.flatnonzero(ok)
        meta=np.column_stack([i,j,x,y,A[i],D[i],p[i],q[i],b[i],u[i],fc,c4,angle,err,fidelity,
                              tau[i],hd,h0,Z-V,U-W])
        ids=np.sort(np.unique(np.round(np.column_stack([i[ii],x[ii],y[ii]]),8),axis=0,return_index=True)[1])
        v=ii[ids]
    return z[v],meta[v],[len(p),count,len(i),len(ii),len(v),int(sum(abs(fc[v])<.1))]
def sweep2(tag='d5gc_cplA',size='8192',seed='7841',pilot='96',cap='14',
           methods='regular:FC,regular:GC,regular:Fd,regular:Cd,fold:FC,expanded:FC,wide:GC',slots='1,4'):
    prev=single.area
    try:
        single.area=color_aim
        single.sweep(tag,size,seed,pilot,cap,methods,slots)
    finally:single.area=prev
    path=Path('runs/'+tag+'.json');r=json.loads(path.read_bytes())
    r['seventh_digest']=hashlib.sha256(Path(__file__).read_bytes()+Path('d5gc_coupled.py').read_bytes()).hexdigest()
    path.write_text(json.dumps(r,indent=1)+'\n')
def run():
    if not Path('runs/d5gc_cplA.json').exists():sweep2()
    if not Path('runs/d5gc_cplFit.json').exists():equal('d5gc_cplA','d5gc_cplFit','4')
    if not Path('runs/d5gc_expandA.json').exists():
        single.sweep('d5gc_expandA','16384','74134','96','16','expanded:F,wide:C')
    if not Path('runs/d5gc_expandFit.json').exists():equal('d5gc_expandA','d5gc_expandFit','4')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
