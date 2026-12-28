"""Continuous material coordinates for search only. Project back to catalogue before retuning.

The relaxed residuals are not eligible and must never be exported for scoring.
"""
import sys,time
from pathlib import Path
import cupy as cp
import numpy as np
from gpu import mod, merit, grids
from base import G,N,V,S,NC,grid,unique,names,load,ok
from duty import pace
from endpoint_seeds import memory

custom=cp.RawModule(code=Path('model.cpp').read_text()+r'''
extern "C" __global__ void batch15(const double *z,const int *s,const double *p,int B,int N,int it,
                                int reps,double *y,double eps) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*reps)return;
 int i=j/reps,h=j%reps,m=N*18+17;
 double x[15],glass[6];
 for(int a=0;a<15;a++)x[a]=z[i*15+a]+(a+1==h?1.e-6:0.);
 for(int a=0;a<6;a+=3){
    double n=1.64+.10*x[a+9],v=50.*exp(.2*x[a+10]),q=.30+.008*x[a+11],d=(n-1.)/v;
    glass[a]=n+(1.-q)*d;glass[a+1]=n;glass[a+2]=n-q*d;
 }
 double *out=y+j*m;
 if(!calc(x,glass,p,N,s[i],it,out,nullptr,eps)){
   for(int l=0;l<m;l++)out[l]=1.;
 }
}
''',options=('--std=c++17',))

space=np.column_stack(((N-1.64)/.1,np.log(V/50.)/.2,(S-.30)/.008))


def evaluate(z,s,k,jac=False):
    p,it=grid(k)
    n=len(p);p=cp.asarray(p)
    z=cp.ascontiguousarray(z)
    assert z.dtype==cp.float64 and s.dtype==cp.int32
    B=len(s);repeat=16 if jac else 1
    y=cp.empty((B,repeat,n*18+NC))
    custom.get_function('batch15')(((B*repeat+63)//64,),(64,),
        (z,s,p,np.int32(B),np.int32(n),np.int32(it),np.int32(repeat),y,np.float64(1.e-5)))
    if jac:y[:,1:]=(y[:,1:]-y[:,0:1])*1.e6
    return y


def run(z,i,s):
    B,D=len(z),15
    center=cp.asarray(space[i].reshape(B,6))
    s=cp.asarray(s,dtype=cp.int32)
    u=cp.concatenate((cp.asarray(z),center),axis=1)
    scale=cp.diag(cp.array([1.,1.,1.,.35,1.,.35,1.,2.,.025]+[1.]*6))
    lower=cp.asarray(np.tile(space[unique].min(0),2))
    upper=cp.asarray(np.tile(space[unique].max(0),2))
    old=grids(cp.asarray(z),cp.asarray(G[i]),s,2,.00001)[:,0]
    test=evaluate(u,s,2)[:,0]
    diff=cp.max(cp.abs(old-test)).item()
    print("initial transform error",diff)
    assert diff<1.e-8
    results=[]
    for k,mu,rho,iters in ((8,.25,.50,19),(1,.67,.18,27),(2,2.,.085,35)):
        penalty=(rho*.001)**2
        stabilizer=cp.diag(cp.array([0.]*9+[penalty]*6))
        lam=cp.full(B,8.e-7)
        def objective(y,x):
            return merit(y,mu)+penalty*cp.sum(cp.square(x[:,9:]-center),axis=1)
        for it in range(iters):
            pace(cp)
            raw=evaluate(u,s,k,True)
            y=raw[:,0]
            J=raw[:,1:,:-NC];T=raw[:,1:,-NC:]
            M=J@J.transpose(0,2,1)+lam[:,None,None]*scale+stabilizer
            b=-J@y[:,:-NC,None]
            b[:,9:,0]-=penalty*(u[:,9:]-center)
            w=cp.linalg.solve(M,cp.concatenate((b,T),axis=2))
            L=T.transpose(0,2,1)@w
            A=cp.ascontiguousarray(L[:,:,1:])
            d=cp.ascontiguousarray(y[:,-NC:]+L[:,:,0])
            alpha=cp.empty_like(d)
            mod.get_function('dual')((B,),(32,),(A,d,alpha,np.int32(9),np.float64(1./mu**2),np.int32(NC)))
            step=w[:,:,0]-(w[:,:,1:]@alpha[:,:,None])[:,:,0]
            trial=u+step
            trial[:,9:]=cp.clip(trial[:,9:],lower,upper)
            take=objective(evaluate(trial,s,k)[:,0],trial)<objective(y,u)
            u=cp.where(take[:,None],trial,u)
            lam=cp.clip(lam*cp.where(take,.34,6.),1.e-12,.02)
        # Only retain latent coordinates and projection distances, never export
        # these interpolated glasses as candidate prescriptions.
        proxy=cp.sqrt(merit(evaluate(u,s,k)[:,0],mu))*1.e3
        results.append((u.get(),proxy.get(),rho))
    return results


def seed_bank():
    bank=[]
    for tag in ('finalists','tangent','r2ch','r2orb0','r2orb1','r2po0','r2po1','r2ron0','r2ron1'):
        with np.load('models/'+tag+'.npz')as q:
            z,i,s,c=[q[k]for k in ['z','i','s','c']]
        order=np.argsort(c)
        order=order[(c[order]<2.8)&np.isin(s[order],[0,3,10,11])&np.isin(i[order],ok).all(axis=1)]
        if tag=='finalists':order=order[:480]
        else:order=order[:160]
        for k in order:
            mode=int(s[k])
            if mode==0 and z[k,0]>0.:mode=10
            bank.append((z[k].copy(),i[k].copy(),mode))
    return list(map(np.stack,zip(*bank)))


def project(u,i,s,c,level):
    # Nearest real spectra in a local dimensionless metric, plus source record.
    Z=cp.asarray(u[:,9:].reshape((-1,3)))
    W=cp.asarray(space[unique])
    ids=[]
    for j in range(0,len(Z),512):
        pace(cp)
        d=cp.sum((Z[j:j+512,None,:]-W[None,:,:])**2,axis=2)
        ids.append(cp.argsort(d,axis=1)[:,:3].get())
    near=unique[np.concatenate(ids).reshape(len(u),2,3)]
    near=np.concatenate((near,i[:,:,None]),axis=2)
    rows=[]
    for a in range(4):
        for b in range(4):
            pair=np.column_stack((near[:,0,a],near[:,1,b]))
            ok=((V[pair[:,0]]-V[pair[:,1]])*(V[i[:,0]]-V[i[:,1]])>0.)
            if not ok.any():continue
            pair=pair[ok]
            m=u[ok,9:].reshape((-1,2,3))
            cost=c[ok]+.035*np.sum((m-space[pair])**2,axis=(1,2))
            x=u[ok,:9].copy()
            n=1.64+.1*m[:,:,0]
            x[:,:2]*=((n[:,0]-1.)/(N[pair[:,0]]-1.))[:,None]
            x[:,2]*=(n[:,1]-1.)/(N[pair[:,1]]-1.)
            x[:,3:6:2]*=N[pair]/n
            rows.append((x,pair,s[ok],cost,np.full(len(pair),level)))
    return rows


def execute(tag):
    start=time.monotonic()
    Z,I,S0=seed_bank()
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)['name'],"starts",len(Z))
    banks=[];diagnostics=[]
    for j in range(0,len(Z),480):
        sl=slice(j,j+480)
        z,i,s=Z[sl],I[sl],S0[sl]
        for x,c,rho in run(z,i,s):
            print("search only",rho,"median relaxed proxy",np.median(c),"seconds",round(time.monotonic()-start,2))
            diagnostics.append((j,rho,len(c),np.min(c),np.median(c)))
            banks+=project(x,i,s,c,rho)
        memory("relax")
    z,i,s,c,rho=map(np.concatenate,zip(*banks))
    groups=s*10000000+i[:,0]*4096+i[:,1]
    order=np.argsort(c)
    _,first=np.unique(groups[order],return_index=True)
    j=order[np.sort(first)[:16384]]
    print("labelled",len(z),"distinct",len(first),"selected",len(j))
    np.savez("models/"+tag+".npz",z=z[j],i=i[j],s=s[j],c=c[j],source=rho[j],
             diagnostic_only=np.array(diagnostics))
    memory("done")


if __name__=='__main__':execute(sys.argv[1])
