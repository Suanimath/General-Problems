"""Orthogonal primary and secondary spectrum on real rays and exact
row-wise decomposition of the paraxial interpolation defects. No judge.
"""
from d5gc_bph import *
from d5gc_target import decomposition,images
def contrasts(X,V,w):
    center=X@w;D=X-center[...,None];U=V-(V@w)[...,None]
    a=((U*U)@w).sum(2);b=((U*D)@w).sum(2)
    H=(b.sum(1)**2/a.sum(1))
    d=b/a;k=a[:,0]+a[:,2];h=a.sum(1)
    # Weighted ANOVA, first separate F/C then their mean against d.
    primary=(d[:,0]-d[:,2])**2*a[:,0]*a[:,2]/k
    other=((b[:,0]+b[:,2])/k-d[:,1])**2*k*a[:,1]/h
    c=center[:,0]-center[:,2];s=.5*(center[:,0]+center[:,2])-center[:,1]
    prim=.5*(c*c).sum(1);sec=(2./3.)*(s*s).sum(1)
    total=np.column_stack([primary,other,prim,sec])*1.e6/3.
    assert abs(total.sum()-decomposition(X,V,w)['C'])<1.e-8
    return dict(fields=total.tolist(),components=total.sum(0).tolist(),
                fc=total[:,[0,2]].sum(),secondary=total[:,[1,3]].sum())
def target_basis(eta):
    return np.array([[1.-eta,0.,0.],[-eta,0.,0.],[0.,1.-eta,0.],[0.,-eta,0.],[0.,0.,1.]])
def quad(W,T):
    q=T.T@W[1:,1:]@T
    g=T.T@W[1:,0]
    v=-np.linalg.solve(q,g)
    return np.r_[1.,T@v],W[0,0]+g@v
def geometry(t,limit):
    L=t['L']
    a,b=(L[:,1]-L[:,2])/(L[:,0]-L[:,2])
    W=t['G']+t['C'];H=W[1:,1:]
    x,m=quad(W,np.eye(5))
    assert limit>m
    inv=np.linalg.inv(H)
    support={}
    rows=[]
    for name,s in [('primary',[1.,-1.]),('secondary',[.5,.5]),('front_error',[a,1.-a]),('rear_error',[b,1.-b])]:
        Z=np.zeros((2,5));Z[0,:2]=s;Z[1,2:4]=s
        y=Z@x[1:];cov=Z@inv@Z.T
        rad=np.sqrt((limit-m)*np.diag(cov))
        delta=y@np.linalg.solve(cov,y)
        support[name]=dict(center=y.tolist(),radius=rad.tolist(),lo=(y-rad).tolist(),
             hi=(y+rad).tolist(),profile=(m+delta)/1200.,condition=delta/(limit-m))
    for mode,s in [('front',a),('rear',b),('pure_primary',.5),('symmetric_secondary',None)]:
        T=target_basis(s or .5)
        if s is None:T=np.abs(T)
        y,d=quad(W,T)
        rows.append(dict(mode=mode,coordinates=y.tolist(),G=y@t['G']@y,C=y@t['C']@y,score=d/1200.))
    return dict(partial=[a,b],reference=t['G'][0,0]+t['C'][0,0],projected=m,
          change=x[1:].tolist(),support=support,restricted=rows)
def raw(c,d,t,n):
    (a,b,g,h),_=one(c,d,t,n)
    return np.array([[a,b],[g,h]])
def rankterms(c,d,t,N,a):
    f,n,r=N
    A=np.array([[0.,0.],[-(c-d)-t*c*d,0.]])
    B=t*np.array([[c,1.],[-c*d,-d]])
    h=raw(c,d,t,n)
    drift=(f-r)*(A-B/(f*r))
    bias=a*(f-n)+(1.-a)*(r-n)
    inv_err=-bias/n**2+a*(f-n)**2/(f*n*n)+(1.-a)*(r-n)**2/(r*n*n)
    error=A*bias+B*inv_err
    u=raw(c,d,t,f);v=raw(c,d,t,r)
    assert max(abs(drift-u+v).max(),abs(error+h-a*u-(1.-a)*v).max())<1.e-10
    return h,drift,error,A*bias,B*inv_err
def rowparts(t):
    L=t['L'];n,m=L
    a=(n[1]-n[2])/(n[0]-n[2])
    c,d,g,h,s,u,v=restore(t['frame'],t['X'],t['Y'],n[1],m[1])
    P,dp,ep,pa,pb=rankterms(c,d,s,n,a)
    R,dr,er,ra,rb=rankterms(g,h,v,m,a)
    T=np.array([[1.,u],[0.,1.]])
    z=np.array([1.,t['Z']])
    results={}
    for name,x,y,w in [('front_n',R,pa,1.),('front_inverse_n',R,pb,1.),
                       ('rear_n',ra,P,1.),('rear_inverse_n',rb,P,1.),
                       ('mean_product',er,ep,1.),('covariance',dr,dp,a*(1.-a))]:
        results[name]=(w*(z@x@T@y)).tolist()
    exact=np.array([a,-1.,1.-a])@t['rows']
    assert np.max(abs(np.array(list(results.values())).sum(0)-exact))<1.e-10
    return dict(weight=a,pieces=results,defect=exact.tolist())
def analyze(tag='d5gc_anomaly',key=KEY):
    t=target_rec(key)
    lim=json.loads(Path('models/d5_bestApex.report.json').read_bytes())['score']*1200.
    X,V,p,w,_,_=images(key,16,64);q=contrasts(X,V,w)
    X,V,p,w,_,_=images(key,32,128);v=contrasts(X,V,w)
    t['transfer'],t['G'],t['C']=transfer(key,16,64)
    reg=geometry(t,lim)
    parts=rowparts(t)
    record=dict(key=key,limit=lim,projection='frozen true slopes, axial/lateral transfer and common focus',
       columns=['axial_FC','axial_d','lateral_FC','lateral_d'],normal=q,dense=v,geometry=reg,exact_transfer=parts)
    print('chromatic',key,q['components'],'FC',q['fc'],'secondary',q['secondary'],flush=True)
    print('ellipsoid',reg['support']['front_error'],flush=True)
    print('defect',parts,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(record,indent=2)+'\n')
def checkfit(src='d5gc_bphFit',tag='d5gc_bphReal'):
    t=target_rec(KEY)
    u=np.load('models/'+src+'.npz');data=json.loads(Path('runs/'+src+'.json').read_bytes())
    info=json.loads(Path('runs/'+data['source']+'.json').read_bytes())
    d=np.load('models/'+data['source']+'.npz')
    results=[];summary=[]
    for k,(z,i,s,g,idx) in enumerate(zip(u['z'],u['I'],u['s'],u['group'],u['idx'])):
        assert (i==t['i']).all() and (d['I'][idx]==i).all()
        try:
            y,a,b=trace(z,i,s,16,64,full=True)
            v,c,l=trace(z,i,s,32,128,full=True)
            y0,p0,b0=trace(z,i,s,16,64,full=True,fixed=True)
        except ArithmeticError: continue
        row=dict(row=k,group=int(g),slot=int(s),mode=info['runs'][g]['mode'],source=int(idx),
             source_distance=d['meta'][idx,-1],score=y@y,slack=min(a),dense=v@v,slack_dense=min(c),
             f=b[9],fc=b[10],fixed=y0@y0,fixgap=y0@y0-y@y,delta=float(np.max(abs(z[:6]-t['x'][:6]))))
        results.append(row)
    for g in np.unique(u['group']):
        sub=sorted([r for r in results if r['group']==g],key=lambda v:v['dense'])
        if not sub:continue
        feasible=[r for r in sub if min(r['slack_dense'],r['slack'])>=0.]
        s=dict(mode=sub[0]['mode'],n=len(sub),potential=len(feasible),best=sub[0],possible=feasible[:1],
              distinct=sum(q['delta']>.05 for q in sub),median=float(np.median([q['dense']for q in sub])))
        print(s['mode'],s['n'],s['potential'],s['best']['dense'],s['best']['slack_dense'],s['distinct'],flush=True)
        summary.append(s)
    record=dict(key=KEY,src=src,digest=hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest(),
                checks=results,summary=summary,per_arm=data['per_arm'])
    Path('runs/'+tag+'.json').write_text(json.dumps(record,indent=2)+'\n')
def run():
    if not Path('runs/d5gc_anomaly.json').exists():analyze()
    if not Path('runs/d5gc_bphReal.json').exists():checkfit()
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
