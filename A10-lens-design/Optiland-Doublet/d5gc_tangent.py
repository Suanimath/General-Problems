"""Free X,Y after fixing p,q,A,D. Multivariate mean-value screening.
The detector remains an arbitrary shared scalar. First use a small subset
of axial rings with guaranteed lower weights from actual opposite spokes.
"""
from d5gc_region import *
from d5gc_raybound import Jet,jet,full
def area(B,data,axis,focus=1):
    x,y,u,v=B.T
    X=Jet(box(.5*(x+y))[:,None,None],Interval(x,y)[:,None,None],float(axis==0))
    Y=Jet(box(.5*(u+v))[:,None,None],Interval(u,v)[:,None,None],float(axis==1))
    p,q,b,h,H=[jet(bracket(F(z)))for z in data.diag['pivots']];f=jet(bracket(F(data.diag['f'])))
    n,m=jet(bracket(data.n1[1])),jet(bracket(data.n2[1]))
    c=[(p/b+(b-1.)/b.square()/X)/(n-1.)/f,(b-1.)/((n-1.)*b*X*f),
          (1.-h)/((m-1.)*h*Y*f),((1.-h)/h.square()/Y-q/h)/(m-1.)/f]
    t=[f*n*b*X,f*(H-X-Y),f*m*h*Y,f*(h-p)/q if focus else jet(0.)]
    return (c,t),[X.i-X.c,Y.i-Y.c]
def axial_bundle(data,rad,colors=(0,1,2)):
    n=jet(glass(data.n1)[:,list(colors),:]);m=jet(glass(data.n2)[:,list(colors),:])
    h=Jet(Interval(rad[None,None,:,0],rad[None,None,:,1]))
    return h,jet(0.),jet(0.),jet(0.),jet(1.),[1./n,n,1./m,m]
def trace2(B,data,grid):
    ax,d=area(B,data,0);ay,_=area(B,data,1)
    X,U=full(ax,grid);Y,V=full(ay,grid)
    def contract(u,v):return u.c+d[0]*u.d+d[1]*v.d
    return contract(X[0],Y[0]),contract(U[0],V[0])
def reduce(A):
    while A.l.shape[1]>1:
        k=A.l.shape[1]
        if k%2:
            m=A.l.shape[0]
            A=Interval(np.column_stack([A.l,np.zeros(m)]),np.column_stack([A.h,np.zeros(m)]))
        A=A[:,::2]+A[:,1::2]
    return A[:,0]
def flatten(A):
    return Interval(A.l.reshape(len(A.l),-1),A.h.reshape(len(A.h),-1))
def weights(rad,colors):
    return box(np.tile(rad[:,2],len(colors))[None])
def reject(R,V,w,threshold):
    # For each ring there is a real radius (possibly selected separately
    # for each colour) attaining the minimum absolute radial displacement.
    # The enclosure of R,V holds for every such radius.
    u,v=.5*(R.l+R.h),.5*(V.l+V.h)
    W=w.l
    d=-(W*u*v).sum(1)/(W*v*v).sum(1)
    P=box(u+v*d[:,None]);B=box(v)
    dot=lambda a,b:reduce(a*b*w)
    bv=dot(B,V)
    valid=(bv.l>0.)|(bv.h<0.)
    alpha=dot(P,V)/Interval(np.where(valid,bv.l,1.),np.where(valid,bv.h,1.))
    cr=dot(P,R)-alpha*dot(B,R)
    den=dot(P,P)-2.*alpha*dot(P,B)+alpha.square()*dot(B,B)
    flag=valid&(den.l>0.)&(cr.square().l>(den*threshold).h)
    return flag
def solve(B,data,rad,colors=(0,1,2),limit=.004301):
    bundle=axial_bundle(data,rad,colors);w=weights(rad,colors)
    lim=box(limit)*9.*1.00000000000001/2500.
    try:R,V=trace2(B,data,bundle)
    except AssertionError:
        if len(B)==1:return np.ones(len(B),bool)
        j=len(B)//2
        return np.concatenate([solve(a,data,rad,colors,limit)for a in (B[:j],B[j:])])
    R=flatten(R);V=flatten(V)
    return ~reject(R,V,w,lim)
def screen(B,data,rad,colors=(0,1,2),maxrays=49152):
    if not len(B):return B
    n=max(1,maxrays//(len(rad)*len(colors)))
    return np.concatenate([z[solve(z,data,rad,colors)]for z in (B[j:j+n]for j in range(0,len(B),n))])
def run(tag='d5gc_tangent',source='d5gc_region',depth='4',cap='7600'):
    tic=time.process_time()
    path=Path('models/'+source+'.npz')
    src=json.loads(Path('runs/'+source+'.json').read_bytes())
    assert src['digest']==hashlib.sha256(path.read_bytes()).hexdigest()
    B=np.load(path)['region'];data=PathGeometry();H=bracket(F(data.diag['pivots'][4])).h
    x,y=float(F(data.diag['X'])),float(F(data.diag['Y']))
    nodes,rad,angles=pupil();fc0=spectral_limits(data);log=[]
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    cfg=dict(source=source,digest=src['digest'],depth=int(depth),cap=int(cap),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for level in range(int(depth)+1):
        stage=folder/('level%02d.npz'%level)
        if stage.exists():
            with np.load(stage)as a:
                assert str(a['cfg'])==json.dumps(cfg)
                B=a['B'];row=json.loads(str(a['row']))
        else:
            if level:B=fc(trim(bisect(B),H),fc0)
            n=len(B);tick=time.process_time()
            B=screen(B,data,rad[[5,12,15]],(1,))
            k=len(B)
            B=screen(B,data,rad[[2,6,11,14,15]],(0,1,2))
            j=len(B)
            if len(B)<1200:B=screen(B,data,rad)
            valid=(B[:,0]<=x)&(B[:,1]>=x)&(B[:,2]<=y)&(B[:,3]>=y)
            assert valid.any()
            row=dict(level=level,initial=n,small=k,medium=j,final=len(B),
                hull=[B[:,0].min(),B[:,1].max(),B[:,2].min(),B[:,3].max()],elapsed=time.process_time()-tick)
            tmp=stage.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,B=B,cfg=json.dumps(cfg),row=json.dumps(row));tmp.replace(stage)
        print(tag,row,flush=True);log.append(row)
        if len(B)>int(cap):break
    f=Path('models/'+tag+'.npz')
    np.savez_compressed(f,region=B)
    rec=dict(cfg=cfg,digest=hashlib.sha256(f.read_bytes()).hexdigest(),levels=log,elapsed=time.process_time()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
