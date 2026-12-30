"""Directed enumeration for the four fixed dimensionless shape targets
and d-line Seidel S,Q. No length cap other than physical necessities.
"""
import d5_sagcoma as sg
from d5_spot import *
import d5_spot as st
from fractions import Fraction as F
BORDER=.00430057285
def rawsrc():
    fr=Path('d5_framelens.h').read_text()
    head=fr[fr.index('DX double midpoint5'):fr.index('struct Matrix5')]
    body=fr[fr.index('struct Frame5'):fr.index('    DX bool make(')]
    tail=fr[fr.index('    DX bool focus('):]
    axis=Path('d5_frameaxis.h').read_text()
    axis=axis.replace('I gap;\n    if(!M.isolate(gap))return 91;','I gap=loadI(spec+2);')
    axis=axis.replace('radius,spec+2*j','radius,spec+4*j')
    assert 'spec+4*j' in axis and 'M.isolate'not in axis
    return '\n'.join([Path('d5_framehost.h').read_text(),Path('r3_box.cu').read_text().split('struct Camera')[0],
      head,Path('d5_sagbox.h').read_text(),body,Path('d5_sagmake.h').read_text(),tail,
      axis,Path('d5_framespot.h').read_text()])
def target():
    x,i,s=load('d5_bestApex')
    q=json.loads(Path('runs/d5_sagcheckB.json').read_text())['anchor']['terms']
    return np.ascontiguousarray(np.r_[sg.normalized(x)[0],q[:2],17.,0.],float)
def allrows():
    cat=np.ascontiguousarray(sg.pairs(1),np.int32)
    assert len(cat)==1125750
    order=list(map(int,np.asarray(unique)[np.argsort(V[unique])]))
    abbe=[(F(G[i,1])-1)/(F(G[i,0])-F(G[i,2]))for i in order]
    lo,hi=np.triu_indices(len(order),1)
    assert np.array_equal(np.asarray(order)[lo],cat[:,0])and np.array_equal(np.asarray(order)[hi],cat[:,1])
    assert all(x<y for x,y in zip(abbe,abbe[1:]))
    T=target()
    assert T[1]>0. and T[3]>0. and F(T[6])*F('6.2499')>101
    a=load('d5_bestApex')[1];k=np.where((cat==a).all(1))[0]
    assert len(k)==1
    return T,cat,int(k[0])
def isolate(P,I,dev=False,src=None):
    lib=build(src if src is not None else rawsrc(),dev)
    T=np.ascontiguousarray(P,float);L=np.ascontiguousarray(G,float);idx=np.ascontiguousarray(I,np.int32)
    n=len(I)
    ax=np.full(n,-10,np.int32);dv=np.zeros(n,np.int32);y=np.zeros((n,3,2))
    if dev:
        import cupy as cp
        fn=lib.get_function('sg_iso5')
        p,g=cp.asarray(T),cp.asarray(L)
        for b in range(0,n,32768):
            end=min(n,b+32768);k=end-b
            ids=cp.asarray(idx[b:end]);a=cp.zeros(k,cp.int32);d=cp.zeros_like(a)
            out=cp.zeros((k,3,2))
            pace(cp);fn(((k+63)//64,),(64,),(p,g,ids,np.int32(k),a,d,out))
            ax[b:end]=a.get();dv[b:end]=d.get();y[b:end]=out.get()
    else:
        fn=lib.sg_iso5;ptr=ct.c_void_p
        fn.argtypes=[ptr]*3+[ct.c_int]+[ptr]*3;fn.restype=None
        fn(T.ctypes.data,L.ctypes.data,idx.ctypes.data,n,ax.ctypes.data,dv.ctypes.data,y.ctypes.data)
    row,col=np.where(np.arange(3)[None,:]<ax[:,None])
    z=y[row,col]
    assert np.all(np.isfinite(z)) and np.all(z[:,1]>z[:,0]) and np.all(z[:,0]>0.)
    return ax,dv,row,col,z
def axis(P,I,f,scale,dev=False,limit=BORDER,src=None):
    lib=build(src if src is not None else rawsrc(),dev)
    T=np.ascontiguousarray(P,float);L=np.ascontiguousarray(G,float);r=radii()
    idx=np.ascontiguousarray(I,np.int32);n=len(idx)
    spec=np.ascontiguousarray(np.column_stack((f,scale)),float)
    assert spec.shape==(n,4)and np.all(np.isfinite(spec))and np.all(scale[:,1]>=scale[:,0])
    flags=np.full(n,-10,np.int32);out=np.zeros((n,12))
    if dev:
        import cupy as cp
        fn=lib.get_function('frame_axis');p,g,rad=map(cp.asarray,[T,L,r])
        for b in range(0,n,16384):
            end=min(n,b+16384);k=end-b
            ids=cp.asarray(idx[b:end]);X=cp.asarray(spec[b:end]);a=cp.zeros(k,cp.int32);v=cp.zeros((k,12))
            pace(cp);fn(((k+63)//64,),(64,),(p,g,ids,rad,X,np.int32(k),np.int32(len(r)),np.float64(limit),a,v))
            flags[b:end]=a.get();out[b:end]=v.get()
    else:
        fn=lib.frame_axis;ptr=ct.c_void_p
        fn.argtypes=[ptr]*5+[ct.c_int]*2+[ct.c_double]+[ptr]*2;fn.restype=None
        fn(T.ctypes.data,L.ctypes.data,idx.ctypes.data,r.ctypes.data,spec.ctypes.data,n,len(r),limit,flags.ctypes.data,out.ctypes.data)
    assert flags.min(initial=0)>=0 and np.all(out[:,:2]==scale)
    assert np.isfinite(out[flags==0]).all()
    return flags,out
def rebuild(P,I,C,f):
    L=G[I];shape=np.broadcast_to(P[:4],(len(C),4))
    M=sg.core0(L,shape);B,b,Z,v=M[:4]
    s,q,w=sg.coeff(M,L[:,1,1],C)
    T=((P[4]-s)*Z+(C*P[5]-q)*v)/((Z*Z+v*v)*w)
    y=sg.fromct(L,shape,B,Z,C,T)
    return sg.recover(y,I,f)
def run(tag='d5_sagCert',size='0',seed='31257',limit='0.00430057285'):
    assert tag.startswith('d5')and not Path('runs/'+tag+'.json').exists()
    dev=os.getenv('DEVICE_RMS')=='gpu';src=rawsrc()
    T,cat,j=allrows();n=int(size);limit=float(limit);tic=time.monotonic()
    select=np.arange(len(cat))if not n else np.unique(np.r_[j,np.random.default_rng(int(seed)).choice(len(cat),n,replace=False)])
    counts=np.zeros(len(select),np.int32);divs=np.zeros_like(counts)
    codes=[];keep=[];bad=[];anchor=[];wid=[];test=[]
    signature=hashlib.sha256(src.encode()+T.tobytes()+cat.tobytes()+G.tobytes()+select.tobytes()
                +radii().tobytes()+str((dev,limit)).encode()).hexdigest()
    dest0=Path("runs")/(tag+"_blocks")
    dest0.mkdir(exist_ok=True)
    hashes=[]
    def block(ids,b):
        p=dest0/("idx%07d.npz"%b)
        if p.exists():
            assert p.with_suffix(".sha256").read_text().strip()==hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p) as data:
                assert str(data['signature'])==signature and np.array_equal(data['ids'],ids)
                return [data[k]for k in ('count','div','row','col','z','status','val')]
        t,v,row,col,z=isolate(T,cat[ids],dev,src)
        F0=np.tile([99.,101.],(len(row),1))
        status,val=axis(T,cat[ids[row]],F0,z,dev,limit,src)
        tmp=p.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,signature=signature,ids=ids,count=t,div=v,row=row,col=col,z=z,status=status,val=val)
        p.with_suffix(".sha256").write_text(hashlib.sha256(tmp.read_bytes()).hexdigest()+chr(10))
        tmp.replace(p)
        return t,v,row,col,z,status,val
    for b in range(0,len(select),16384):
        ids=select[b:b+16384]
        t,v,row,col,z,status,val=block(ids,b)
        hashes.append((dest0/("idx%07d.sha256"%b)).read_text().strip())
        counts[b:b+len(t)]=t;divs[b:b+len(t)]=v
        if (t<0).any():bad.extend(ids[t<0].tolist())
        r=ids[row]
        F0=np.tile([99.,101.],(len(r),1))
        wid.append(float(np.ptp(z,axis=1).max(initial=0.)))
        k=np.flatnonzero((status==0)|(status>=90))
        codes.append(status)
        if len(k):keep.append((r[k],col[k],F0[k],val[k],status[k]))
        if np.any(r==j):
            idx=np.where(r==j)[0]
            anchor.extend(np.column_stack((status[idx],val[idx])).tolist())
            print('reference',j,len(idx),status[idx],val[idx,0:4],flush=True)
        if b%65536==0:
            print(b+len(ids),hist(t),hist(status),round(time.monotonic()-tic,2),flush=True)
        good=np.where((status==0)|((status>=6)&(status<90)))[0];good=good[::max(1,len(good)//12)][:16]
        if len(good):
            ii=cat[r[good]]
            xx=rebuild(T,ii,z[good].mean(1),np.full(len(ii),100.))
            result=sg.direct(xx,G[ii])-T[4:6]
            for l,(x,i,c) in enumerate(zip(xx,ii,good)):
                try:rr,gg,b0=ref.trace(x,i,10,16,32)
                except ArithmeticError:continue
                u=rr.reshape(3,3,-1,2)[0].ravel()
                test.append([int(r[c]),float(abs(result[l]).max()),float(u@u-val[c,3]),float(rr@rr)])
    allcodes=np.concatenate(codes)
    assert counts.clip(min=0).sum()==len(allcodes)
    assert len(anchor)and min(q[0]for q in anchor)==0
    if test:assert np.min(np.array(test)[:,2])>-1.e-9
    ids,branch,f,data,flags=[np.concatenate(q)for q in zip(*keep)]
    dest=Path('runs/'+tag+'.npz')
    np.savez_compressed(dest,ids=ids,branch=branch,pairs=cat[ids],f=f,info=data,status=flags,
       index=select,counts=counts,divisions=divs,cuts=allcodes)
    cfg=dict(stage='cubic',sample=len(select),size=n,seed=int(seed),catalog=digest(cat),glass=digest(np.ascontiguousarray(G[unique],float)),
        target=T.tolist(),limit=limit,hardware='GPU FP64'if dev else 'CPU directed FP64',signature=hashlib.sha256(src.encode()).hexdigest(),
        block_hashes=hashes,block_size=16384,block_env=signature,counts=hist(counts),lost=bad,divisions=hist(divs),root_total=len(allcodes),widest=max(wid),cuts=hist(allcodes),
        survivors=len(ids),unresolved=hist(flags),anchor=j,entry=anchor,checks=test,saved=digest(ids),digest=digest(data),
        archive=hashlib.sha256(dest.read_bytes()).hexdigest(),elapsed=time.monotonic()-tic)
    print('finish',cfg['counts'],len(bad),len(ids),cfg['unresolved'],len(test),'maxwidth',cfg['widest'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
