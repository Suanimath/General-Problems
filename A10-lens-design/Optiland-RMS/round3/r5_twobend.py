"""Pair allocation across the stop with an exact Petzval subtotal
per side. Input and output are candidate states, never credentials for
competition eligibility. Screening radius comes from a paraxial edge
bundle, independent of the real-ray scorer.
"""
from r5_pairbend import *
import hashlib

def window(c,n,m,scale,range0,ct=2.):
    # Finite bounds are only for generating seeds. The centre thickness
    # condition is clipped here. Tilted-ray and edge checks are separate.
    E,F,H,K,X,Y,U,V=c
    one=np.ones_like(X)
    lo=-range0*one;hi=range0*one
    for a,b in ((H,E-ct/(n*scale)),(-K,F-ct/(m*scale))):
        w=-b/np.where(a!=0.,a,1.)
        lo=np.where(a>0.,np.maximum(lo,w),lo)
        hi=np.where(a<0.,np.minimum(hi,w),hi)
        hi=np.where((a==0.)&(b<0.),-np.inf,hi)
    ok=(H>0.)&(K>0.)&(E>0.)&(F>0.)&(lo<=hi)&(U>0.)&(V>0.)
    s=np.clip(peak(c),lo,hi)
    low=np.minimum(value(c,lo),value(c,hi));high=value(c,s)
    return ok,lo,hi,low,high
def near(c,interval,target):
    ok,a,b,low,hi=interval
    choices=roots(c,target)
    good=(choices>=a[...,None]-1.e-10)&(choices<=b[...,None]+1.e-10)
    u=np.where(abs(choices[...,0])<abs(choices[...,1]),0,1)
    u=np.where(good[...,0]&~good[...,1],0,u);u=np.where(~good[...,0]&good[...,1],1,u)
    return ok&good.any(-1),np.take_along_axis(choices,u[:,None],-1)[:,0]
def parax(X):
    # A d-line marginal and field ray provide an approximate *ranking*
    # aperture. Actual finite-ray heights are used after materialization.
    z,G=qc.unpack(X);n=G[:,:,1]
    M,T=transfer(X)
    scale=-49.5*M[:,2]
    m=49.5/(2.*4.08*scale)
    p=np.zeros_like(m);q=np.full_like(m,np.tan(np.deg2rad(14.)))
    h=-T[:,1]*q/T[:,0]
    a=[]
    for i in range(12):
        N=n[:,i//2]
        a.append(np.abs(m)+np.abs(h))
        s=.01*(N-1.)*z[:,i]*(-1)**i
        p=p-s*m;q=q-s*h
        if i!=11:
            t=z[:,i+12]/(1. if i%2 else N)
            m=m+p*t;h=h+q*t
    y=np.array(a).T
    return scale,np.repeat(y.reshape(-1,6,2).max(2),2,1),-M[:,0]/M[:,2]+.05*z[:,24]
def merit(X,ref,penalty):
    scale,radii,bfd=parax(X)
    z,G=qc.unpack(X);c=.01*z[:,:12];t=z[:,12:23]
    radius=np.minimum(radii[:,1:],radii[:,:-1])
    def sag(w):
        return w*radius**2/(1.+np.sqrt(np.maximum(0.,1.-(w*radius)**2)))
    ct=(t*scale[:,None])-np.where(np.arange(11)%2,0.,2.)
    et=(t+sag(c[:,1:])-sag(c[:,:11]))*scale[:,None]-np.where(np.arange(11)%2,0.,1.)
    bad=np.minimum(np.column_stack([ct,et,1.-abs(c*radii),bfd*scale-10.,80.-scale*(t.sum(1)+bfd)]),0.)
    delta=(X[:,:25]-ref[:,:25])*qc.metric[:25]
    cost=np.sum(delta**2,1)+penalty*np.sum(bad**2,1)
    cost[(scale<=.2)|(scale>4.)|~np.isfinite(cost)]=np.inf
    return cost,bad.min(1),ct.min(1)
def paired(X,I,target,mix=1.,radius=6.,ct=2.,penalty=25.,nc=5):
    # Preserve the input powers and air gaps. Share the target over two
    # disjoint principal offsets, one in each triplet on either side of S6.
    M,T=transfer(X);scale=-49.5*M[:,2]
    a,b,e,p,l,r,g=layers(X);n=qc.G[I,1]
    p0=petzval(X).sum(1)
    delta=mix*(target-p0)
    best=np.full(len(X),np.inf);bestx=X.copy()
    report=np.full((len(X),9),np.nan);inside=np.zeros(len(X),int);accepted=np.zeros(len(X),int)
    for j in (0,1):
        for k in (3,4):
            first,second=line_heads(X,I,j),line_heads(X,I,k)
            val0=value(first,0.);val1=value(second,0.)
            e0=window(first,n[:,j],n[:,j+1],scale,radius,ct)
            e1=window(second,n[:,k],n[:,k+1],scale,radius,ct)
            combined=delta+val0+val1
            lower=np.maximum(e0[3],combined-e1[4])
            upper=np.minimum(e0[4],combined-e1[3])
            good=e0[0]&e1[0]&(lower<=upper)
            inside+=good.astype(int)
            # Linearized minimum-norm split avoids forcing an arbitrary
            # 50/50 correction where only one block has leverage.
            def slope(c):
                E,F,H,K,X,Y,U,V=c
                return U/E-V/F
            u=slope(first)**2;v=slope(second)**2
            pref=val0+delta*u/(u+v)
            distance=np.maximum(0.,upper-lower)
            aims=[np.clip(t,lower,upper)for t in (pref,val0,val0+delta)]
            aims+=[lower+t*distance for t in np.linspace(.05,.95,nc)]
            for b0 in aims:
                ok0,d0=near(first,e0,b0)
                ok1,d1=near(second,e1,combined-b0)
                ids=np.flatnonzero(good&ok0&ok1)
                if not len(ids):continue
                x=X[ids];i=I[ids]
                s=bend(bend(x,i,j,d0[ids]),i,k,d1[ids])
                # Tangent and path length signs must not be inferred here.
                cost,sl,center=merit(s,x,penalty)
                valid=np.isfinite(cost)
                A,B=transfer(s)
                err=np.abs(petzval(s).sum(1)-p0[ids]-delta[ids])
                valid&=(err<1.e-9)&(metric_error(A,M[ids])<1.e-8)&(metric_error(B,T[ids])<1.e-8)
                accepted[ids]+=valid.astype(int)
                q=np.flatnonzero(valid&(cost<best[ids]))
                loc=ids[q];best[loc]=cost[q];bestx[loc]=s[q]
                report[loc]=np.column_stack((np.full(len(q),j),np.full(len(q),k),d0[loc],d1[loc],err[q],sl[q],center[q],cost[q],delta[loc]))
    return bestx,np.column_stack((inside,accepted,report))

def panel(tag='r5_bendA',src='p4gLeft',count='400'):
    a=dict(np.load('models/'+src+'.npz'));ref=dict(np.load('models/'+str(a['src'])+'.npz'))
    visits={};chosen=[];seen=set()
    for j in np.argsort(a['rank'],kind='stable'):
        key=tuple(a['I'][j]);k=a['anchor'][j]
        if key in seen:continue
        seen.add(key)
        chosen.append((visits.get(k,0),len(chosen),j));visits[k]=visits.get(k,0)+1
    ix=np.array([j for h,n,j in sorted(chosen)[:int(count)]])
    I=a['I'][ix];X=a['x'][ix];base=ref['x'][a['anchor'][ix]].copy()
    inherit=base.copy();inherit[:,25:]=qc.h[I].reshape(len(X),18)
    target=petzval(base).sum(1)
    stack=[X,inherit];names=['QR','power'];notes=[];trace=[]
    for mode,Y in [('QR',X),('power',inherit)]:
        for share,center in [(1.,2.),(.35,1.83)]:
            label=mode+'-'+str(share)
            with np.errstate(all='ignore'):
                W,H=paired(Y,I,target,share,6.,center,18.,4)
                W0,Q=transfer(W);M,T=transfer(Y)
            ok=H[:,1]>0
            assert np.isfinite(W).all()
            assert np.allclose(W0,M,atol=1.e-8) and np.allclose(Q,T,atol=1.e-8)
            assert np.max(abs(W[:,13:23:2]-Y[:,13:23:2]))<1.e-8
            assert np.max(abs(layers(W)[3]-layers(Y)[3]))<1.e-8
            w=petzval(W).sum(1);b=petzval(Y).sum(1)
            err=np.max(abs(w[ok]-(1.-share)*b[ok]-share*target[ok]),initial=0.)
            assert err<1.e-9
            note=dict(label=label,size=len(W),interval=int(sum(H[:,0]>0)),matched=int(sum(ok)),
                      near=int(sum(H[:,7]>=-1.e-2)),center=int(sum(H[:,8]>=-1.e-6)),max_error=float(err))
            notes.append(note);names.append(label);stack.append(W);trace.append(H)
            print(note,flush=True)
    d=len(names)
    np.savez_compressed('models/'+tag+'.npz',x=np.vstack(stack),I=np.tile(I,(d,1)),prior=np.tile(inherit,(d,1)),
                        arm=np.repeat(np.arange(d),len(X)),names=names,src=src,origin=ix,info=trace)
    qc.save('runs/'+tag+'.json',dict(src=src,group=len(ix),names=names,formulas=notes,score='prescreen only'))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
