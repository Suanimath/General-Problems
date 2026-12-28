"""Unfold the rounded pupil, check affine position and slope enclosures,
and replay common-sensor minimisations without symmetry on the host.
"""
from r3_mirror import *
from r3_joint_audit import loadfile,recheck
import r3_couplet as optic


@lru_cache(None)
def build():
    s=hostsrc()
    assert s.count('emit(out,img.x);emit(out,img.y);')==1
    s=s.replace('emit(out,img.x);emit(out,img.y);',
        'emit(out,img.x);emit(out,path.p.x/path.w);emit(out,img.y);emit(out,path.p.y/path.w);')
    with tempfile.TemporaryDirectory()as tmp:
        p=Path(tmp)/'slopes.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
             '-shared','-fPIC','-x','c++','-','-o',str(p)],input=s.encode(),check=True)
        m=ct.CDLL(str(p))
        m.apply.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.c_void_p]
        m.apply.restype=ct.c_int
    return m


def direct(x,g):
    nodes,_,ang=pupil()
    y=np.empty((3,3,1024,2,2,19))
    u=(x,g,nodes,ang)
    assert all(q.flags.c_contiguous and q.dtype==np.float64 for q in u)
    assert build().apply(*[q.ctypes.data for q in u],1024,1,y.ctypes.data)
    assert np.isfinite(y).all()and (y[...,-1]>=0.).all()
    return y


def expand(data):
    v,k,d=tables()
    r=data.reshape(3,1072,2,2,19)
    assert np.min(r[...,18])>=0.
    out=np.empty((3,3,1024,2,2,18))
    for f in range(3):
        ids=np.arange(1024)//64 if f==0 else 16+(f-1)*528+k[:,0]
        for j in (0,1):
            scale=iv.Interval(d[:,2*j],d[:,2*j+1]) if not f else iv.box(np.where((k[:,1]==1)&(j==0),-1.,1.))
            a=r[:,ids,j if f else 0,:,:18]
            b=iv.Interval(a[...,0::2],a[...,1::2])*scale[None,:,None,None]
            out[f,:,:,j,:,::2]=b.l
            out[f,:,:,j,:,1::2]=b.h
    return out


def products(x,wt,stored,axis):
    X=np.array(x,dtype=np.longdouble)
    v=(X[...,0::2]+X[...,1::2])*.5
    w=wt.astype(np.longdouble)
    if not axis:v-=np.sum(w[None,:,None,None]*v,axis=1,keepdims=True)/w.sum()
    A=(w[None,:,None]*v[:,:,:,0]).transpose(0,2,1)@v.reshape(len(v),v.shape[1],18)
    a=A.reshape(len(v),4,9)
    z=stored[:,:76].reshape(len(v),4,19)
    lo=z[:,:,:18:2];hi=z[:,:,1:18:2]
    gap=np.maximum(lo-a,a-hi)
    diff=float(np.max(gap))
    assert diff<1.e-13 and np.min(z[:,:,18])>=0.
    aa,ab,ba,bb=np.sum(a[:,:,0],axis=0)
    return (float((aa-ab*ba/bb)*2500/9),diff)


def spot(X,g,Q,tests):
    nodes,rad,ang=pupil()
    W=nodes[None,None,:,2,None].astype(np.longdouble)
    norm=3.*W.sum()
    t=np.array(X.mean(axis=2))
    best=[]
    for param in tests:
        x=t[:,0]+t[:,1:]@param
        box=np.stack((x,x),axis=1)
        # Separate air faces, no reflected or radial equivalence.
        a=optic.run_cpu(box,g,nodes,ang,0)[...,0].astype(np.longdouble)
        box[6,:]+=1.
        b=optic.run_cpu(box,g,nodes,ang,0)[...,0].astype(np.longdouble)-a
        for y in (a,b):y-=np.sum(W*y,axis=(1,2),keepdims=True)/norm
        d=-np.sum(W*a*b)/np.sum(W*b*b)
        merit=float(np.sum(W*(a+d*b)**2)*2500/9)
        assert merit>=max(Q[0,0],Q[1,0])-1.e-9
        if merit<=.00430065:
            assert np.max(Q[:,4])<=d<=np.min(Q[:,5])
        best.append([float(d),merit])
    assert Q[1,2]-1.e-8<=best[0][1]<=Q[1,3]+1.e-8
    return best


def pilot(tag='r3dualCheck',out='r3dualHost'):
    iv.REAL=np.float64
    d,y=loadfile(tag)
    doc,h=loadfile(d['entry'])
    assert d['source']==doc['file'] and d['partition']==check()
    P=catalog();x=coordinates(doc['origin'],doc['scale'],doc['focus_scale'])
    assert np.array_equal(x,y['chart']) and d['picks']==y['indices'].tolist()
    tests=np.vstack([np.zeros((1,8)),2.*np.random.default_rng(627).integers(2,size=(25,8))-1.])
    rows=[]
    nodes,rad,ang=pupil()
    for i,k in enumerate(d['picks']):
        g=G[P[k]]
        old=direct(x,g)[...,:18]
        oldlo,oldhi=old[...,0::2],old[...,1::2]
        u=expand(y['br'][i]);lo,hi=u[...,::2],u[...,1::2]
        assert np.all(oldlo<=hi) and np.all(lo<=oldhi)
        ar=y['ar'][i]
        assert np.array_equal(ar,y['br'][i].reshape(3,1072,4,19)[:,:16,:2].reshape(48,2,19))
        a=products(ar[None,:,:,:18],np.tile(rad[:,2],3),y['az'][i],True)
        b=products(u.transpose(0,3,1,2,4,5).reshape(6,3072,2,18),np.tile(nodes[:,2],3),y['bz'][i],False)
        Q=np.array([d['checks'][1][key][i]for key in ('axis','full')])
        for (value,_),q in zip((a,b),Q):assert q[2]-1.e-10<=value<=q[3]+1.e-10
        checks=spot(x,g,Q,tests)
        rows.append(dict(id=k,axis=a,full=b,bounds=Q.tolist(),intersections=lo.size,spots=checks))
        print('checked',k,lo.size,a,b,checks[0])
    path=Path('runs/'+out+'.json')
    path.write_text(json.dumps(dict(entry=tag,input=d['file'],rows=rows,tests=tests.tolist()),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':pilot(*sys.argv[1:])

