"""Petzval-preserving three-surface changes in an arbitrary paraxial block.

The two redistributing spacings can lie anywhere inside the two halves.
Endpoint compatibility is verified by independent matrix multiplication.
"""
from f4_colour import *
def indices(glass,k=1):
    n=np.ones(13);n[1::2]=glass[:,k];return n
def system(x,glass,k=1):
    n=indices(glass,k);l=x[12:23]/n[1:12]
    p=x[:12]*.01*np.diff(n)
    return p,l,1/(n[1:]*n[:-1])
def matrix(p,l,i=0,j=11):
    a=1.;b=0.;c=0.;d=1.
    for m in range(i,j+1):
        c-=p[m]*a;d-=p[m]*b
        if m!=j:a+=l[m]*c;b+=l[m]*d
    return np.array([a,b,c,d])
def inside(p,l,i,j):
    # U maps immediately after interface i to just before interface j.
    a,b,c,d=1.,l[i],0.,1.
    for m in range(i+1,j):
        c-=p[m]*a;d-=p[m]*b
        a+=l[m]*c;b+=l[m]*d
    return np.array([a,b,c,d])
def factors(old,bnew):
    A,B,C,D=old
    a,b,c,d,e,f,g,h=bnew
    return np.array([(B*a-f-A*b)/(B*b),(e*b+f*d-B)/(b*f),(B*h-b-D*f)/(B*f)])
def coefficients(A,B,D,I,u,target):
    # Homogeneous numerator B b(t) f(t) times Petzval change.
    a,b,c,d,e,f,g,h=I
    z=(u[0]*(B*a-f-A*b)*f+u[1]*B*(e*b+f*d-B)+u[2]*(B*h-b-D*f)*b-
       target*B*b*f)
    return z
def roots(y0,y1,y2):
    # Exact polynomial coefficients up to roundoff by symmetric sampling.
    s=max(abs(y0),abs(y1),abs(y2))
    if s<1.e-12:return ()
    q=.5*(y1+y2)-y0;d=.5*(y1-y2)
    if abs(q)<1.e-11*s:
        return () if abs(d)<1.e-12*s else (-y0/d,)
    disc=d*d-4*q*y0
    if disc<0:return ()
    r=-.5*(d+np.copysign(np.sqrt(disc),d))
    if r==0:return (0.,)
    return r/q,y0/r
def combinations_for(x,g,new,allow=None):
    P,L,w=system(x,g);p,l,u=system(x,new)
    # Transport all d-line powers and reduced propagation first.
    p=P.copy();l=L.copy()
    n=indices(new)
    trial=transfer(x,g,new)
    extra=x[12:23].sum()-trial[12:23].sum()
    lower=np.array([2. if i%2==0 else 1.e-7 for i in range(11)])
    # EFL correction common to the two designs.
    scale=-x[24]*matrix(P,L)[2]
    lower/=scale
    target=P@w-p@u
    for i,j,k in combinations(range(12),3):
        if allow is not None and not allow(i,j,k):continue
        subset=[i,j,k]
        A,B,C,D=matrix(P,L,i,k)
        if abs(B)<.03:continue
        weights=u[subset]
        needed=target+weights@p[subset]
        for r in range(i,j):
            for s in range(j,k):
                lo=lower[r]-trial[12+r];hi=trial[12+s]-lower[s]+extra
                if not hi>lo+1.e-8:continue
                # The two inside matrices are affine in t.
                def blocks(t):
                    a=l.copy();a[r]+=t/n[r+1];a[s]+=(extra-t)/n[s+1]
                    return np.r_[inside(p,a,i,j),inside(p,a,j,k)]
                old=blocks(0.)
                diff=blocks(1.)-old
                step=max(1.,abs(lo),abs(hi))
                vals=[coefficients(A,B,D,old+t*diff,weights,needed)for t in (0.,step,-step)]
                for root in roots(*vals):
                    t=root*step
                    if t<lo-1.e-8 or t>hi+1.e-8:continue
                    M=old+t*diff
                    if min(abs(M[1]),abs(M[5]))<1.e-6:continue
                    newp=factors((A,B,C,D),M)
                    v=trial.copy();v[12+r]+=t;v[12+s]+=extra-t
                    v[subset]=newp*100/np.diff(n)[subset]
                    if vmax(v-x)<1.e-5:continue
                    if vmax(v[:12])>15:continue
                    a,b,c=system(v,new)
                    checks=[vmax(matrix(a,b)-matrix(P,L)),abs(a@c-P@w),
                            abs(v[12:23].sum()-x[12:23].sum())]
                    if max(checks)>1.e-8:continue
                    yield v,(i,j,k,r,s,t,extra-t),checks
def geometry(key='f4c'):
    if key=='f4c':
        b=Branch(read(key));x=b.origin.copy()
    else:b,x=anchor(key)
    return b,x
def coarse(b,x,q=(3,8)):
    e=b.values(x,q)
    if e is None:return np.inf
    f,_,c,_,_=e
    return float(np.sqrt(f+.03*np.sum(np.minimum(c,0.)**2)))
def trial(b,x):
    # The final report must be qualified separately by f4_verify.py.
    for pass_no,(q,limit) in enumerate([
        ([(4,8,.05,.04,36),(5,10,.55,.04,34)],.32),
        ([(6,14,12.,.015,48),(7,16,120.,.008,28)],.195),
        ([(9,24,2000.,.001,30),(10,32,2.e6,.001,34)],0.)]):
        v=optimize(b,x,1.,q)
        if v is None:break
        x=v;p=details(b,x,(16,64) if pass_no==2 else (7,18))
        if p['status']!='ok':break
        p['stage']=pass_no
        if p['rms']>limit or p['margin']<-.5:break
    else:return x,p
    return x,p if 'p'in locals() else dict(status='failed')
def scan(key='f4c',prefix='f4triplet',keep='54'):
    b,x=geometry(key)
    rows=[];trials=[]
    for v,meta,checks in combinations_for(x,b.glass,b.glass):
        q=coarse(b,v)
        rows.append(dict(system=plain(meta),errors=plain(checks),start=q if np.isfinite(q)else None))
        trials.append(v)
    print('scan',key,'count',len(rows),'valid',sum(r['start'] is not None for r in rows),flush=True)
    if not rows:return
    good=sorted([i for i,r in enumerate(rows)if r['start']is not None],key=lambda i:rows[i]['start'])
    print('start quantiles',np.quantile([rows[j]['start']for j in good],[0,.25,.5,.9,1]))
    indices=[]
    for i in good:
        if not all(np.linalg.norm(position(trials[i],trials[j]))>.03 for j in indices):continue
        indices.append(i)
        if len(indices)>=int(keep):break
    out=np.array(trials)
    for j,i in enumerate(indices):
        a,p=trial(b,trials[i])
        rows[i]['result']=p;out[i]=a
        print(j,i,'start',round(rows[i]['start'],5),'end',short(p),'stage',p.get('stage'),flush=True)
    np.savez('runs/'+prefix+'.npz',seeds=trials,final=out,selection=indices)
    write(prefix,dict(key=key,rows=rows,indices=indices,evals=b.count))
if __name__=='__main__'and sys.argv[1]=='scan':scan(*sys.argv[2:])
