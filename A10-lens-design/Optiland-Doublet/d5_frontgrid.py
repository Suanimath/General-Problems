"""Rigorous contraction of both free front coordinates and focal length.

Frozen u,z,B,k match the four binary64 entries in runs/d5_focuslaw.json.
Includes no upper bound on a physical length beyond proved inequalities.
When a directed enclosure is inconclusive, flags >=90 are always kept.
"""
from d5_spot import *
from d5_focuslaw import Q,scene,aslens,values,lawshape
import d4_native as ref
def datum():
    a=json.loads(Path('runs/d5_focuslaw.json').read_text())
    assert a['catalog']==digest(np.ascontiguousarray(G[unique],'<f8'))
    return np.array(a['inputs'])
def ranges(tag='d5_rectangle'):
    p=datum()
    u,z,B,k,_=map(Q,p)
    A=B+k*z;P=(u-z)/B;R=(1+z)/A
    low=Q(21,129);cols=[]
    for i in unique:
        fr,n,cr=map(Q,G[i]);s=n-1
        kap=u*Q('6.24989')/(101*s)
        assert 0<kap<B and cr<n<fr
        r0=(1-B)/(B-kap);r1=Q('18.11001')*s/n;w1=(1/kap-1)*r1/(1+r1)
        assert Q('.01')<r0<r1<12 and 0<w1<9
        for N in fr,cr:
            q=(N-1)/s;d=(N-n)/(s*N)
            assert q>0 and N>1
            case=[(B+d*((w-s)*H-1/q)/(1-d*w))/u for H in (low,1)for w in (0,9)]
            a=q*P;b=q*R;K=k*n/N
            cols.append((1-d*9,low-d*(1-low),1+9*min(d,0)*(1-low)/low,
                   min(case),max(case),a+b-K*a*b,1-K*b,r0,r1,w1))
    cols=list(zip(*cols));bot=list(map(min,cols));top=list(map(max,cols))
    dmin=bot[3]*bot[5]-top[6]
    assert dmin>0 and min(bot)>0
    def lower(x):return np.nextafter(float(x),-np.inf)
    def upper(x):return np.nextafter(float(x),np.inf)
    res=dict(catalog=digest(np.ascontiguousarray(G[unique],'<f8')),p=p[:4].tolist(),
        spectra=len(unique),rectangle=[[.01,12.],[0.,9.],[99.,101.]],rho='6.24989',
        denominator_min=lower(dmin),exact=str(dmin),Hmin=str(low),
        keys=['1-9d','H_N','1+9*min(d,0)*j','Xi_min','Xi_max','phi','D','r0','r1','w1'],
        bounds=[[lower(a),upper(b)]for a,b in zip(bot,top)])
    print('checked',len(unique),res['denominator_min'],res['bounds'][:3],res['bounds'][-1])
    Path('runs/'+tag+'.json').write_text(json.dumps(res,indent=1)+'\n')
def records():
    p=datum();a=json.loads(Path('runs/d5_rectangle.json').read_text())
    assert a['p']==p[:4].tolist()and a['catalog']==digest(np.ascontiguousarray(G[unique],'<f8'))
    data=json.loads(Path('runs/d5_corner.json').read_text())
    file=Path('runs/d5_corner.npz')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==data['data']
    with np.load(file) as t:
        I=t['order'][np.column_stack(np.where(t['mask']))]
    assert I.shape==(data['kept'],2) and np.all(V[I[:,1]]>V[I[:,0]])
    anchor=load('d5_bestApex')[1];idx=np.flatnonzero((I==anchor).all(1))
    assert len(idx)==1
    return p[:4],np.ascontiguousarray(I,np.int32),int(idx[0])
def skeleton():
    base=Path('d5_framehost.h').read_text()+'\n'+Path('r3_box.cu').read_text().split('struct Camera')[0]
    fr=Path('d5_framelens.h').read_text()
    header=fr[fr.index('struct Frame5'):fr.index('    DX bool make(')]
    method=Path('d5_frontmake.h').read_text().replace('b0[','this->b[').replace('v0[','this->v[')
    rest=fr[fr.index('    DX bool axis('):]
    rest=rest.replace('I p=-(X+e*dX)+D*(y+e*dy);','I p=-power0[k]+e*(-dX+D*dy);')
    rest=rest.replace('image=(y+e*dy)*radius/w;','image=(image0[k]+e*dy)*radius/w;')
    assert 'image0' in rest and 'power0' in rest
    gram=Path('d5_frameaxis.h').read_text().split('DX void put5')[0]
    field=Path('d5_framespot.h').read_text().split('#ifndef __CUDACC__\nextern "C" void frame_spot')[0]
    return '\n'.join((base,Path('d5_frontbound.h').read_text(),header,method,rest,gram,field))
def code():
    return skeleton()+'\n'+Path('d5_frontscreen.h').read_text()
def testbox(P,I,X,steps=10,used=16,n=0,fields=2,limit=.0043005729001,dev=False,src=None):
    lib=build(code() if src is None else src,dev)
    m=len(I);pairs=np.ascontiguousarray(I,np.int32)
    spec=np.array(X,float,order='C',copy=True);flags=np.full(m,-1,np.int32);res=np.zeros((m,4))
    if n==0:fields=0
    a,g,r,u,t=[np.ascontiguousarray(v,float)for v in(P,G,radii(),pupil()[2],pairs_of_nodes(n or 8))]
    assert pairs.shape==(m,2)and spec.shape==(m,3,2)and a.shape==(4,)
    assert 0<=used<=16 and 0<=fields<=2 and np.all(spec[:,:,0]<=spec[:,:,1])
    if dev:
        import cupy as cp
        fn=lib.get_function('front_grid')
        ap,gg,rad,an,tab=map(cp.asarray,[a,g,r,u,t])
        batch=min(32768,max(128,1048576//(n or 1)))
        for lo in range(0,m,batch):
            sl=slice(lo,lo+batch);ids,boxes=map(cp.asarray,[pairs[sl],spec[sl]])
            b=len(ids);status=cp.full(b,-1,cp.int32);out=cp.zeros((b,4))
            pace(cp)
            fn(((b+63)//64,),(64,),(ap,gg,ids,rad,an,tab,np.int32(len(t)),boxes,
                *map(np.int32,[b,steps,used,fields]),np.float64(limit),status,out))
            flags[sl]=status.get();res[sl]=out.get();spec[sl]=boxes.get()
    else:
        ptr=ct.c_void_p;J=ct.c_int
        fn=lib.front_grid
        fn.argtypes=[ptr]*6+[J,ptr]+[J]*4+[ct.c_double,ptr,ptr]
        fn.restype=None
        fn(*(v.ctypes.data for v in (a,g,pairs,r,u,t)),len(t),spec.ctypes.data,m,steps,used,fields,
                 limit,flags.ctypes.data,res.ctypes.data)
    assert np.min(flags,initial=0)>=0 and np.isfinite(spec).all() and np.isfinite(res).all()
    assert np.all(spec[:,:,0]>=X[:,:,0]) and np.all(spec[:,:,1]<=X[:,:,1]) and np.all(spec[:,:,0]<=spec[:,:,1])
    cuts=(flags>=6)&(flags<=11)
    assert np.all(res[cuts,:2].max(axis=1)>limit)
    return flags,spec,res
def wide(n):
    return np.tile([[.01,12.],[0.,9.],[99.,101.]],(n,1,1))
def reference():
    x,i,obj=scene('d5_bestApex');u,z,B,k,A=obj['Y']
    h,g,_,_,_,xx=obj['source']
    r=(1+h*u)/(1+h*xx)-1
    return np.array([r,-xx*r/u,x[8]+100.])
def truex(I,X):
    p=datum()
    v=np.column_stack([aslens(G[I],dict(Y=p),lawshape(p,*X[:,:2].T),100.)[:,:6],
                 np.tile([0.,.5,0.],(len(I),1))])
    f=X[:,2]
    v[:,:3]*=100./f[:,None];v[:,3:6]*=f[:,None]*.01;v[:,8]=f-100.
    return v
def check(tag='d5_frontcheck',count='1800'):
    tic=time.monotonic()
    P,cat,j=records();rng=np.random.default_rng(722)
    dev=os.getenv('DEVICE_RMS')=='gpu'
    ids=np.r_[j,rng.choice(len(cat),int(count),replace=False)]
    I=cat[ids]
    # Contraction cannot remove a focal-feasible point satisfying the front bounds.
    flags,X,_=testbox(P,I,wide(len(I)),used=0,steps=21,dev=dev)
    assert flags[0]==0 and (X[0,:,0]<=reference()).all() and (X[0,:,1]>=reference()).all()
    ok=flags==0
    I=I[ok];X=X[ok]
    p=rng.uniform(X[:,:,0],X[:,:,1]);p[0]=reference()
    q,_,h=values(G[I],datum(),*p[:,:2].T);u,z,B,k=P
    s=G[I[:,0],1]-1
    r,w,f=p.T
    keep=(abs(q)*f<.1)&(h<B)&(u*6.2499/(f*s)*(1+w+w/r)<1)
    assert keep[0]
    I=I[keep];p=p[keep]
    # Include feasible near-anchor perturbations and broad independent material points.
    zz=reference()[None,:]+rng.uniform([-0.022,-.0015,-2.],[.022,.0015,0.],(30,3))
    I=np.vstack([I,np.tile(cat[j],(len(zz),1))]);p=np.vstack([p,zz])
    out=truex(I,p);truth=np.full((len(I),6),np.nan)
    for k0,(x,i)in enumerate(zip(out,I)):
        try:
            a,g,b=ref.trace(x,i,10,16,32)
            truth[k0]=a@a,min(g[:8]),abs(.005-g[2]),g[4],1.005-g[2],b[21]/(100.+x[8])
        except ArithmeticError:pass
    good=np.isfinite(truth[:,0])&(truth[:,3]>=1.e-12)
    assert good[0]
    p=p[good];I=I[good];truth=truth[good]
    res=[]
    for width,nn in [(0.,0),(.002,0),(.001,8),(0.,1024)]:
        b=len(p) if nn<1024 else min(len(p),24)
        L=p[:b];Z=truth[:b]
        X=np.empty((b,3,2))
        X[:,:,0]=np.maximum(wide(b)[:,:,0],L-width*np.array([1.,.12,6.]))
        X[:,:,1]=np.minimum(wide(b)[:,:,1],L+width*np.array([1.,.12,6.]))
        # Validate the signed chief separately from the energy test.
        probe=code().replace('if(ch==4)return 4;', 'if(ch)return ch;put5(save,chief.h);put5(save+2,chief.p);return 0;')
        cf,_,cp=testbox(P,I[:b],X,used=16,steps=8,limit=1.e4,dev=dev,src=probe)
        assert not np.any((cf>0)&(cf<90))
        ok=cf==0
        yy=cp[ok];h=yy[:,:2].mean(1);d=yy[:,2:].mean(1);ang=np.tan(np.pi/60.)
        chief=(h+d*Z[ok,5])/np.sqrt(1.-d*d)/ang
        err=float(np.max(abs(chief-Z[ok,4])))
        print('direct chief',hist(cf),err,flush=True)
        if width==0.:assert err<2.e-10
        ecode=code().replace('if(chief.dist(sine,cosine,defocus))return 5;', '')
        fl,v,rb=testbox(P,I[:b],X,used=16,steps=8,n=nn,limit=1.e7,dev=dev,src=ecode)
        assert np.all((v[:,:,0]<=L)&(L<=v[:,:,1]))
        assert np.all((fl==0)|(fl>=90))
        gap=Z[:,0]-rb[:,:2].max(1)
        assert np.min(gap)>-1.e-8
        if nn==1024:
            assert abs(gap[0])<1.e-10
            assert np.max(abs(gap[fl==0])/np.maximum(1.,Z[fl==0,0]))<1.e-8
        flags,_,rr=testbox(P,I[:b],X,used=16,steps=10,n=nn,dev=dev)
        assert np.all((flags==0)|(flags>=90)|(Z[:,0]>.0043005728999)|(Z[:,2]>.005)) and flags[0]==0
        row=dict(cases=b,chief_error=err,width=width,samples=nn,anchor_full=float(Z[0,0]),anchor_bound=float(rb[0,:2].max()),
            min_margin=float(np.min(gap)),flags=hist(flags),acc=float(np.max(np.abs(gap))))
        res.append(row);print(row,flush=True)
    print(reference(),cat[j],j,time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(rows=res,idx=j,position=reference().tolist(),
       signature=hashlib.sha256(code().encode()).hexdigest(),seed=722,device=dev,elapsed=time.monotonic()-tic),indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
