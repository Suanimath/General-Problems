"""Transfer both F-C response targets to real materials in a line-conic chart.
Every root is a starting point only. Rank by finite axial rays, colour and
Petzval only after reconstructing the rear surfaces and real thicknesses.
"""
from d4_inverse import *

def reference(key):
    if ':' in key:
        tag,num=key.split(':')
        a=np.load('models/'+tag+'.npz')
        x=a['z'][int(num)];L=G[a['I'][int(num)]]
    else:
        x,i,_=load(key);L=G[i]
    h,u,A,t,g,d,f=unpack(x,L)
    da,dc=ends(x,L)
    return np.r_[h,u,A,t,g,d,f,da,dc,L[0,1],L[1,1]]

def desired():
    p=json.loads(Path('runs/d4project.json').read_text())
    z,G0,df,ids=setup('r3limit')
    d=np.r_[p['responses']['both']['velocity'],0.,0.]
    corners=[]
    for t in (0.,.2,.5,1.,2.):
        p=z+t*d
        L,cv,th=lens(p,G0)
        a,b=ends(parameters(p,L,df),L)
        corners.append([a,b])
    return np.asarray(corners)
def proposals(k,j,ref,mode,seed,branch,quota,target):
    M=len(unique)
    p=np.column_stack((unique[k//M],unique[k%M]))
    s=G[p];n,m=s[:,:,1].T
    rng=np.random.default_rng([seed,int(k[0]),j])
    h0,u0,A0,t0,b0,d0,f0,x0,y0,n0,m0=ref
    q=rng.uniform(-1.,1.,(9,len(k)))
    f=np.full(len(k),np.clip(f0,99.00001,100.99999))
    if mode in (0,1,5):
        h=np.full(len(k),h0);u=np.full(len(k),u0)
        b=np.full(len(k),b0);t=t0*n/n0
        if mode==1:
            # retain the chief placement of an actual physical front end
            t=np.full(len(k),t0)
            h=1.-(1.-h0)*(n-1.)*n0/(n*(n0-1.))
            u=(n-1.)*(u0+(1.-h0)*n0/t0)*h/((n0-1.)*h0)-(1.-h)*n/t
    elif mode in (2,3,6):
        scale=.06 if mode==2 else .28

        h=h0+q[0]*scale
        u=u0*np.exp(2.*scale*q[1])
        t=t0*n/n0*np.exp(1.75*scale*q[2])
        b=b0*np.exp(scale*4.*q[3])
    else:
        t=2.1+210.*((q[0]+1.)*.5)**1.4
        b=.04+75.*((q[1]+1.)*.5)**2
        h=np.maximum(.1,1.+(q[2]-.14)*t*.0065)
        u=np.exp(np.log(.014)+q[3]*1.33)
        u[V[p[:,0]]>V[p[:,1]]]*=-1.
    if mode>=3:f=np.clip(f+q[5]*1.5,99.00001,100.99999)
    Z=np.zeros((len(k),9));Z[:,0]=100.*(1.-h)*n/(t*(n-1.))
    Z[:,1]=100.*(u+n*(1.-h)/t)/(h*(n-1.))
    Z[:,3]=t*.1;Z[:,4]=b*.1;Z[:,7]=.5;Z[:,8]=f-100.
    if mode<2:dx=x0;dy=y0
    elif mode==2:dx,dy=target[3]
    elif mode in (4,5):dx=dy=0.
    else:
        # Drive spectral axial error and pupil magnification separately.
        dy=y0+q[7]*3.e-6
        dx=x0+(y0-dy)*A0*f+.00072*q[8]
    roots,disc=rear(Z,s,dx,dy)
    ret=[];size=[int((disc>=0.).sum())]
    for arm,(Y,U,good) in enumerate(roots):
        span=(U>=.99)&(U<10.) if branch=='expand' else (U>.52)&(U<1.1)
        hit=good&span&(Y[:,5]>.1999)&(Y[:,5]<110.)&(abs(Y[:,2])<22.)&(p[:,0]!=p[:,1])
        size.append(int(hit.sum()))
        if not np.any(hit):continue
        ids=p[hit];z=Y[hit];L=s[hit];A=U[hit]
        a,u,w,t,g,d,f=unpack(z,L)
        dx0,dy0=ends(z,L)
        diff0=dx0-(dx[hit] if np.ndim(dx) else dx)
        diff1=dy0-(dy[hit] if np.ndim(dy) else dy)
        err=np.maximum(abs(diff0),100.*abs(diff1))

        e,pen,sp,co,pe=features(a,u,w,t,g,d,f,L)
        design=[e+pen+.025*(sp+co)+.07*pe,e+pen+.3*sp+.4*co+pe,
                e+.40*pen+.10*pe,.1*e+pen+sp+co+.16*pe,e+.05*pen+.0008*co]
        for b in [0,1]:
            ix=np.flatnonzero((err<1.e-8)&((V[ids[:,0]]>V[ids[:,1]])==b))
            jn=min(len(ix),quota)
            if not jn:continue
            for cat,price in enumerate(design):
                pick=ix[np.argpartition(price[ix],jn-1)[:jn]]
                ret.append((ids[pick],z[pick],np.column_stack((price[pick],np.full(jn,4*cat+arm*2+b),A[pick],err[pick]))))
    return ret,np.array(size)
def lift(tag,base='d4exp1',branch='expand',modes='0123456',quota='55',seed='3155'):
    t0=time.monotonic()
    ref=reference(base)
    tgt=desired()
    M=len(unique);K=int(quota)
    records=[];info=[]
    np.seterr(over='ignore',invalid='ignore',divide='ignore')
    for j in map(int,modes):
        result=[];sizes=np.zeros(3,int)
        for start in range(0,M**2,65536):
            k=np.arange(start,min(start+65536,M**2))
            group,num=proposals(k,j,ref,j,int(seed),branch,K,tgt)
            sizes+=num;result+=group
        if not result:continue
        I,Z,ranking=map(np.vstack,zip(*result))
        keep=[];seen=set()
        for g in np.unique(ranking[:,1]):
            idx=np.flatnonzero(ranking[:,1]==g)
            n=0
            for i in idx[np.argsort(ranking[idx,0])]:
                key=tuple(I[i])
                if key in seen:continue
                seen.add(key);keep.append(i);n+=1
                if n>=K:break
        kp=np.asarray(keep,int)
        print('L',tag,j,len(kp),sizes,np.min(ranking[kp,0]),time.monotonic()-t0,flush=True)
        records.append((I[kp],Z[kp],np.column_stack([ranking[kp],np.full(len(kp),j)])))
        info.append(dict(chart=j,pass_sizes=sizes.tolist(),retained=len(kp),max_error=float(ranking[kp,3].max())))

    I,X,R=map(np.vstack,zip(*records))
    np.savez('models/'+tag+'.npz',I=I,z=X,rank=R,seed=int(seed),branch=branch,base=base)
    P.joinpath(tag+'_targets.json').write_text(json.dumps(dict(tags=modes,charts=info,n=M*M,quota=K,base=base,
          branch=branch,reference=ref.tolist(),target=tgt.tolist(),seconds=time.monotonic()-t0),indent=1)+'\n')
if __name__=='__main__':lift(*sys.argv[1:])

