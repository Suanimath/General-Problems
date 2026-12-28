"""Directed glass screening on a joint shape/focal-length chart.
The proposed centre of the interval least-squares problem is approximate.
Only a directed lower bound at that point is used to discard any pair.
"""
from r3_charts import *
from duty import pace
import cupy as cp


def source():
    return (Path('r3_box.cu').read_text().split('extern "C"')[0]+
        '\nDX bool pos(I x){return x.a>0.&&x.valid();}\n'+
        Path('r3_couplet.cpp').read_text()+'\n'+Path('r3_couplet.cu').read_text())


@lru_cache(None)
def module():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


@lru_cache(None)
def cache():
    P=catalog()
    nodes,rad,ang=pupil()
    return P,cp.asarray(P),cp.asarray(G),cp.asarray(nodes),cp.asarray(rad),cp.asarray(ang)


def gate(x,idx):
    P,p,g,*_=cache()
    L=len(idx);code=cp.empty(L,cp.int32);v=cp.empty((L,4))
    pace(cp)
    module().get_function('screen')(((L+127)//128,),(128,),
       (x,g,p,cp.asarray(idx),np.int32(L),np.int32(len(P)//2),code,v))
    return code.get(),v.get()


def axial(x,p,mode=1):
    P,_,g,nodes,rad,ang=cache()
    N=len(p)
    a=cp.empty((N,48))
    pace(cp)
    module().get_function('axial')((N,),(64,),
       (x,g,p,np.int32(N),rad,np.int32(mode),a))
    v=a.get()
    y=iv.box(0.)
    for col in v.T:y+=iv.box(col)
    return (y*2500./9.).l


def allray(x,p,mode=1,trace=False,iterations=21):
    P,_,g,nodes,rad,ang=cache()
    N=len(p)
    v=cp.empty((N,3,3,1024,2,2))
    pace(cp)
    module().get_function('raybox')((N*72,),(128,),(x,g,p,np.int32(N),nodes,ang,np.int32(mode),v))
    out=cp.empty((N,6,2))
    pace(cp)
    module().get_function('clipnorm')((6*N,),(128,),(v,nodes,np.int32(N),np.int32(iterations),out))
    q=out.get()
    val=iv.box(0.)
    for col in q[:,:,0].T:val+=iv.box(col)
    return (val*2500./9.).l,q[:,:,1].min(axis=1),v.get() if trace else None


def pilot(tag='r3coupletPilot'):
    t=time.monotonic();P,p,g,*_=cache()
    ix=np.where((P==load('r3focus')[1]).all(1))[0]
    assert len(ix)==1
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
             kernel=digest(source().encode()),reference=int(ix[0]),tests=[])
    print(doc['device'],len(P))
    for scale in ('0','1/128','1/32','1/8','1/2','1'):
        x=cp.asarray(chart('r3oct4t',scale))
        A=np.sort(np.unique(np.r_[ix,np.arange(0,len(P),37)])).astype(np.int32)
        z,q=gate(x,A)
        assert z[A==ix[0]]==0
        mask=A[z==0]
        xx=cp.ascontiguousarray(p[mask])
        a=axial(x,xx)
        Y=mask[a<=.00430065]
        U=Y[::max(1,len(Y)//127)]
        Y0=np.sort(np.unique(np.r_[ix,U])).astype(np.int32)
        tests=[]
        for mode in [0,1]:
            y,w,v=allray(x,cp.ascontiguousarray(p[Y0]),mode,True)
            m=np.flatnonzero(Y0==ix[0])[0]
            assert w[m]>2.999999
            assert np.all(v[m,...,0]<=v[m,...,1])
            size=(v[m,...,1]-v[m,...,0]).max(axis=(1,2,3)).tolist()
            b=dict(fused=mode,full=int(len(Y0)),count=int((y<=.00430065).sum()),center=float(y[m]),widths=size,
                missing=int((w<2.999999).sum()))
            if scale=='0':assert abs(y[m]-report('r3focus')['score'])<1.e-10
            tests.append(b)
        record=dict(scale=scale,gates=np.bincount(z+1,minlength=6).tolist(),passed_axial=len(Y),modes=tests)
        print(scale,record['gates'],len(Y),len(Y0),[(k['count'],k['center'],max(k['widths']))for k in tests],
             round(time.monotonic()-t,2))
        doc['tests'].append(record)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


def run(tag,origin='r3oct4t',scale='1/32',fx=None,stride='1',offset='0',mode='1',threshold='.00430065'):
    stride,offset,mode=map(int,(stride,offset,mode))
    limit=float(threshold)
    t=time.monotonic();P,p,g,*_=cache()
    ix=np.where((P==load('r3focus')[1]).all(1))[0]
    assert len(ix)==1 and 0<=offset<stride and mode in (0,1)
    i=np.arange(offset,len(P),stride,dtype=np.int32)
    B=chart(origin,scale,fx);x=cp.asarray(B)
    z,q=gate(x,i)
    print('gate',len(i),np.bincount(z+1,minlength=6),round(time.monotonic()-t,3))
    use=np.where(z<=0)[0]
    assert np.all(np.isfinite(q))
    # Archive the index, decision and lower bounds. The four directed
    # area endpoints are stored for all pairs reaching the colour test.
    l=np.zeros(len(i));w=np.zeros(len(i))
    for k in range(0,len(use),8192):
        sl=use[k:k+8192]
        l[sl]=axial(x,cp.ascontiguousarray(p[i[sl]]),mode)
    ids=use[l[use]<=limit]
    print('axis',len(use),len(ids),round(time.monotonic()-t,3))
    upper=l.copy()
    for k in range(0,len(ids),384):
        sl=ids[k:k+384]
        a,w[sl],_=allray(x,cp.ascontiguousarray(p[i[sl]]),mode)
        upper[sl]=np.maximum(l[sl],a)
        if k and k%12288==0:print('dense',k,len(ids),round(time.monotonic()-t,3))
    assert np.all(np.isfinite(upper))
    retained=use[upper[use]<=limit]
    idx=i[retained]
    if ix[0]%stride==offset:
        assert np.sum(idx==ix[0])==1
    data=Path('runs/'+tag+'.npz')
    np.savez_compressed(data,index=i,code=z.astype(np.int8),area=q[(z<=0)|(z==4)],
            axis=l,dense=upper,min_weight=w,ids=idx,pair=P[idx])
    doc=dict(tag=tag,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
       kernel=digest(source().encode()),file=digest(data.read_bytes()),pairs=digest(P.tobytes()),origin=origin,
       scale=scale,focus_scale=fx or scale,box=B.tolist(),mode=mode,stride=stride,offset=offset,
       count=len(i),limit=limit,screen_histogram=np.bincount(z+1,minlength=6).tolist(),
       full=len(ids),retained=len(idx),missing=int(np.sum(w[ids]<2.999999)),
       reference=int(ix[0]),seconds=time.monotonic()-t)
    data.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(tag,'retained',len(idx),'missing',doc['missing'],'seconds',round(doc['seconds'],2))


if __name__=='__main__':
    if len(sys.argv)==1:pilot()
    else:run(*sys.argv[1:])

