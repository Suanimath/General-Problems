"""Direct construction test. Keep one rear conjugate and thickness,
then require all three line powers and back focuses to coincide.
Every regular spectrum pair has at most one such design at these data.
There are no merit-function updates of any shape coordinate here.
"""
from r3_triplet import *
from base import G,V,N,unique,save,measure,load
import numpy as np
from gpu import cp,grids,NC
from duty import pace
import sys,time


def glass(n,m):
    a,b,c=n.T;f,i,k=m.T
    s=(b-c)/(a-c);S=s*a/b;z=(i-k)/(f-k);Z=z*f/i
    P=(Z-s)*(S-z)/((S-s)*(Z-z))
    R=(S-Z)/(a*c*(s-Z))
    df=(a-1)*(1/a-R);dc=(c-1)*(1/c-R)
    hf=(a-1)/a-P*df;hc=(c-1)/c-P*dc
    d1=(df-dc)/(1/f-1/k);d=dc+(1.-1./k)*d1
    H1=(hf-hc)/(f-k);H0=hc-H1*k
    return P,R,d1,d,H0+H1+P*d,H0+P*d1


def chart2(K,A,U):
    P,R,d1,d,L,E=K
    w=(1-A-U)/d
    y=(U+(1-A)*w*d1)/(U*(P/w+E)+L*w*d1)
    h=w/y
    g=1-A-U-y*L
    c1=(1-h)/g
    c2=(P/h-1)/g
    c0=c1*(1-y)-w*R/g
    c3=(1+w*d1/U)/A
    return c0,c1,c2,c3,y/c0,g,U


def cheap(c,n,m,f):
    c0,c1,c2,c3,t,g,u=c
    nF,n,nC=n.T;mF,m,mC=m.T
    a=1-t*c0*(n-1)/n;p=(n-1)*(c0-c1*a)
    b=a-g*p;v=-p-c2*(m-1)*b
    A=b+u*v/m;F=-v-(m-1)*c3*A
    r=(m-1)*(c2-c3+(m-1)*c2*c3*u/m)
    ab=(n-1)*(mF-mC)-(m-1)*(nF-nC)
    # The ray kernel uses |A| in [0.25,100] for the positive-focus branch.
    test=(t*f>=2.)&(g>=0.)&(u*f>=2.)&(p*ab>0.)&(r*ab<0.)&(A>=.25)&(A<=100.)&(abs(F-1)<1.e-6)
    # Necessary at the front physical stop, also useful to screen its tangent plane.
    return test


def coords(c,f):
    c0,c1,c2,c3,t,g,u=c
    z=cp.zeros((len(t),9))
    z[:,0]=c0*(100./f);z[:,1]=c1*(100./f);z[:,2]=c2*(100./f)
    z[:,3]=t*f*.1;z[:,4]=g*f*.1;z[:,5]=u*f*.1
    z[:,7]=.5;z[:,8]=f-100.
    return z


def detector(z,g,s,k):
    y=grids(z,g,s,k,0.)[:,0,:-NC]
    q=z.copy();q[:,6]+=10.
    d=grids(q,g,s,k,0.)[:,0,:-NC]-y
    scale=(d*d).sum(axis=1)
    z=z.copy()
    z[:,6]-=10.*cp.sum(y*d,axis=1)/cp.maximum(scale,1.e-22)
    z[:,6]=cp.maximum(z[:,6],10.*(60.-(z[:,8]+100.)*gaussian_A(z,g)))
    r=grids(z,g,s,k,0.)[:,0]
    return z,1.e3*cp.linalg.norm(r[:,:-NC],axis=1),r[:,-NC:].max(axis=1)


def gaussian_A(z,g):
    n,m=g[:,0,1],g[:,1,1]
    a=1-z[:,3]*z[:,0]*.1*(n-1)/n
    p=(n-1)*(z[:,0]-z[:,1]*a)*.01
    b=a-10*z[:,4]*p
    return b-10*z[:,5]*(p+.01*z[:,2]*(m-1)*b)/m


def candidate(n,m,c,idx,f,stop=0):
    z=coords(c,f)
    s=cp.full(len(z),stop,dtype=cp.int32)
    if not stop:s=cp.where(z[:,0]>=0,cp.int32(10),s)
    g=cp.ascontiguousarray(cp.stack((n,m),axis=1))
    out=[]
    for l in range(0,len(z),2048):
        h=slice(l,l+2048)
        x,r,v=detector(z[h],g[h],s[h],4)
        take=(v<1.e-10)&cp.isfinite(r)
        out.append(cp.column_stack((r[take],idx[h][take],s[h][take],x[take])).get())
        pace(cp)
    return np.concatenate(out)if out else np.empty((0,13))


def fpcases(label,rows,fun,f):
    rows=rows[np.argsort(rows[:,0])]
    winners=[]
    for r in rows[:min(48,len(rows))]:
        i=r[1:3].astype(int);s=int(r[3])
        n,m=[list(map(Q,G[j]))for j in i]
        c,t,g,u=design=fun(n,m)
        a,b=check(design,n,m)
        assert g>0 and t>0 and u>0
        assert a[0]==a[1]==a[2] and b[0]==b[1]==b[2]==1
        z=np.array([float(x)*100./f for x in c[:3]]+[float(x)*f*.1 for x in (t,g,u)]+[0.,.5,f-100.])
        cross=float(np.max(abs(np.delete(z-r[4:],6))))
        assert cross<1.e-4
        y,ch,_=detector(cp.asarray(z[None,:]),cp.asarray(G[i][None,:,:]),cp.array([s],dtype=cp.int32),5)
        x=y.get()[0]
        val,v,st=measure(x,i,s,5,0.)
        if v>1.e-10:continue
        assert abs(float(ch[0])-val)<1.e-7
        winners.append((float(val),x,i,s,dict(material=[names[j]for j in i],rms_um=float(val),slot=s,
             A=float(a[0]),U=float(u),recovered_z_diff=cross,exact_gaussian_equations=True,
             z=x.tolist(),geometry_mm=st[:8].tolist())))
    winners.sort(key=lambda t:t[0])
    if winners:
        _,z,i,s,v=winners[0]
        save(label,z,i,s,k=5,eps=0.)
        print('best regular inverse',v)
    return [x[-1]for x in winners]


def run():
    t0=time.monotonic()
    print('hardware',cp.cuda.runtime.getDeviceProperties(0)['name'])
    data,c,t,g,u,n,m=readopt(Path('models/r3focus.report.json'))
    A,F=response(c,t,g,u,n,m)
    A=A[1];U=F[1]*u;f=float(1/F[1])
    print('fixed',float(A),float(U),f)
    labels=dict(total=0,positive_tug=0,element_signs=0,front_screen=0,regular_real=0,
                sufficient_rejections_est=0)
    pool=cp.asarray(unique)
    index=cp.asarray(G)
    rows=[]
    for j in range(0,len(pool),128):
        l=pool[j:j+128]
        x=cp.repeat(l,len(pool));y=cp.tile(pool,len(l))
        pair=cp.column_stack((x,y))[x!=y]
        n,m=index[pair[:,0]],index[pair[:,1]]
        K=glass(n,m);P,R,d1,d,L,E=K
        h0=L/d
        labels['sufficient_rejections_est']+=int(((0<R)&(R<1)&(d<0)&(L>0)&(d1<0)&
                                                    (h0<=P)&(P<=1)&(d1<=E)&(E<=h0*d1)).sum())
        cc=chart2(K,float(A),float(U))
        cc=[q+cp.zeros_like(d) if np.isscalar(q) else q for q in cc]
        labels['total']+=len(n)
        labels['positive_tug']+=int(((cc[4]*f>=2.)&(cc[5]>=0.)).sum())
        ok=cheap(cc,n,m,f)
        labels['element_signs']+=int(ok.sum())
        ok=ok&(cp.maximum(abs(cc[0]),abs(cc[1]))<f/6.25)
        labels['front_screen']+=int(ok.sum())
        if int(ok.sum()):rows.append(candidate(n[ok],m[ok],[x[ok]for x in cc],pair[ok],f))
        pace(cp)
    rows=np.concatenate(rows)if rows else np.empty((0,13))
    labels['regular_real']=len(rows)
    print(labels)
    result=fpcases('r3ideal',rows,lambda n,m:inverse(n,m,A,U),f)
    assert labels['total']==2251500
    doc=dict(counts=labels,ratio_A=float(A),ratio_U=float(U),f_mm=f,candidates=result,
        wall_seconds=time.monotonic()-t0)
    Path('runs/r3ideal.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('time',time.monotonic()-t0)


if __name__=='__main__':run()
