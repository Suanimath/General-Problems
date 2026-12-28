"""All wavelengths, all catalog pairs, all EFL 99..101 mm, and *any*
detector distance for one fixed front geometry. Quadratic Taylor enclosures.
"""
from r3_glass import *
from r3_stationary import exact
from duty import pace
from r2_path import box,Interval

q=Interval((-1./box(101.)).l,(1./box(99.)).h)
LIMIT=.00430065


def divide(X,Y):
    a,b,e=Y
    C,B,R=X
    u=C/a
    v=(B-b*u)/a
    return u,v,(R-e*(u+q*v)-b*v)/(a+q*(b+q*e))


def moment_bound(mom,pieces=24):
    # dims N x <number fields> x A,B,C x [a,b,remainder] x low,high
    assert np.isfinite(mom).all() and (mom[...,0]<=mom[...,1]).all()
    T=box(0.)
    for j in range(mom.shape[1]):T+=Interval(mom[:,j,:,:,0],mom[:,j,:,:,1])
    out=np.zeros(len(mom))
    coeff=np.zeros((len(mom),3,2))
    ok=(T[:,2,0]+q*(T[:,2,1]+q*T[:,2,2])).l>0.
    A,B,C=([T[ok,j,l] for l in range(3)]for j in range(3))
    a,b,e=B
    norm=(a.square(),2.*a*b,2.*a*e+(b+q*e).square())
    D=[x-y for x,y in zip(A,divide(norm,C))]
    D=[2500.*d/9. for d in divide(D,(box(1.),box(2.),box(1.)))]
    a,b,e=D
    coeff[ok]=np.stack([np.column_stack((w.l,w.h))for w in D],axis=1)
    edges=np.linspace(q.l,q.h,pieces+1)
    assert edges[0]<=q.l and edges[-1]>=q.h
    low=np.full(int(ok.sum()),np.inf)
    for u,v in zip(edges,edges[1:]):
        t=Interval(u,v)
        low=np.minimum(low,(a+t*b+t.square()*e).l)
    out[ok]=np.maximum(low,0.)
    return out,coeff


def arrays(k='r3focus',dr=0.):
    x=exact(report(k))
    if dr:
        # Rectangular physical range in first three radii and three lengths.
        # BFD and the fourth curvature are unrestricted except for the rules.
        C=[]
        for j,a in enumerate(x):
            eps=Q(dr) if j<6 else Q(0)
            if j<3:
                assert 1/a>eps
                lo,hi=1/(1/a+eps),1/(1/a-eps)
            else:lo,hi=a-eps,a+eps
            C.append([iv.bracket(lo).l,iv.bracket(hi).h])
    else:C=[iv.bracket(v).pair()for v in x]
    return np.array(C)


def run(tag='r3focal',dr=0.,key='r3focus'):
    import cupy as cp
    start=time.monotonic()
    print('start',key,dr,cp.cuda.runtime.getDeviceProperties(0)['name'])
    mod=cp.RawModule(code='\n'.join(Path(p).read_text()for p in ['r3_box.cu','r3_focal.cu']),
            options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    task=mod.get_function('necessary')
    a0=mod.get_function('axial_poly')
    full=mod.get_function('full_poly')
    X=arrays(key,dr)
    P=catalog()
    nodes,rad,ang=pupil()
    x,gg,p,z,r,t=map(cp.asarray,(X,G,P,nodes,rad,ang))
    code=cp.empty(len(P),dtype=cp.int32)
    task(((len(p)+127)//128,),(128,),(x,gg,p,np.int32(len(p)),code))
    codes=code.get()
    assert np.all(codes>=0)
    w=np.where(codes==0)[0]
    print('ordered counts',np.bincount(codes),'seconds',round(time.monotonic()-start,1))
    chunks=[]
    for a in range(0,len(w),32768):
        pace(cp)
        block=cp.ascontiguousarray(p[w[a:a+32768]])
        v=cp.zeros((len(block),1,3,3,2))
        a0(((len(block)+127)//128,),(128,),(x,gg,block,np.int32(len(block)),r,v))
        chunks.append(v.get())
    low,_=moment_bound(np.concatenate(chunks))
    idx=w[low<=LIMIT]
    print('axis retained',len(idx),'seconds',round(time.monotonic()-start,1))
    result=[];vals=[]
    for a in range(0,len(idx),384):
        pace(cp)
        block=cp.ascontiguousarray(p[idx[a:a+384]])
        v=cp.zeros((len(block),3,3,3,2))
        full((3*len(block),),(64,),(x,gg,block,np.int32(len(block)),z,t,v))
        # If a field fails, zeroing its contribution remains a lower bound.
        value,coeff=moment_bound(v.get(),pieces=64)
        result.append(value);vals.append(coeff)
        if a%3840==0:print('offset',a,'min',np.min(value),'seconds',round(time.monotonic()-start,1))
    values=np.concatenate(result);coeff=np.concatenate(vals)
    selected=np.where(values<=LIMIT)[0]
    anchor=G[load(key)[1]]
    base=np.flatnonzero((G[P[idx]]==anchor).all(axis=(1,2)))
    assert len(base)==1 and base[0] in selected
    table=[]
    for j in np.argsort(values)[:20]:
        a=P[idx[j]]
        row=dict(labels=[names[k]for k in a],lower=float(values[j]),reference=bool(j==base[0]),
                 coefficients=coeff[j].tolist())
        table.append(row)
    for row in table[:6]:print(row['labels'],row['lower'])
    receipt=dict(reference=key,shape=X.tolist(),delta_mm=dr,threshold=LIMIT,total=len(P),
             codes=np.bincount(codes).tolist(),passed_necessary=len(w),passed_axis=len(idx),
             retained=len(selected),others=len(selected)-1,first=table)
    np.savez_compressed('runs/'+tag+'.npz',codes=codes.astype(np.int8),axis=low,index=idx,i=P[idx],
            lower=values,coeff=coeff,retained=selected)
    Path('runs/'+tag+'.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('retained',len(selected),'time',round(time.monotonic()-start,1))


if __name__=='__main__':run(sys.argv[1],float(sys.argv[2])if len(sys.argv)>2 else 0.)

