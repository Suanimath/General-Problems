"""FP64 search with real constant pupil coordinates on a spherical stop."""
import r3_curved as h
import r3_dense as dense
from r3_physical import *
from base import measure


def source():return h.source()


def full_source():
    m=Path('model.cpp').read_text()
    p=m[m.index('  double frac='):m.index('  if(info) {')]
    c=m[m.index('  double r1='):m.index('  return M+17;')]
    raw=Path('r3_dense.cu').read_text()
    raw=h.substitute(raw,'front=true,','front=false,')
    b='Ray r={6.25*p[0],6.25*p[1],0.,sa,ca};'
    raw=h.substitute(raw,b,b+r'''
        double R0=r.x*r.x+r.y*r.y,D0=1.-c[0]*c[0]*R0;
        if(!(D0>1.e-10))a[8]=1.;
        r.y-=(sa/ca)*c[0]*R0/(1.+sqrt(fmax(0.,D0)));''')
    return m+'\n'+raw.replace('/*GAUSSIAN*/',p.replace('return 0;','return;')).replace('/*CHECKS*/',c)


@lru_cache(None)
def kit():
    opt=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')
    t=cp.RawModule(code=source(),options=opt)
    u=cp.RawModule(code=full_source(),options=opt)
    return t.get_function('normal_rays'),t.get_function('take_step'),u.get_function('rays5'),u.get_function('reduce5'),cp.asarray(angles())


def flow(z,g,num,grid,penalty,lam,step,diagnostic=False):
    norm,take,_,_,ang=kit()
    nodes=ring(*grid);B=len(z);N=len(nodes)
    assert z.flags.c_contiguous and g.flags.c_contiguous and z.dtype==g.dtype==cp.float64
    gram=cp.empty((B,40));raw=cp.empty((B if diagnostic else 1,3,3,N,2,8))
    history=cp.zeros((B,53))
    for j in range(num+1):
        pace(cp)
        norm(((B+1)//2,),(64,),(z,g,nodes,ang,np.int32(B),np.int32(N),gram,np.int32(diagnostic),raw))
        take(((B+63)//64,),(64,),(z,g,gram,history,np.int32(B),np.int32(j==0),np.int32(j==num),
                     np.float64(penalty),np.float64(lam),np.float64(step)))
    if diagnostic:return history,raw
    return history


def full(x,p):
    _,_,first,last,_=kit()
    z=cp.ascontiguousarray(cp.asarray(x));g=cp.asarray(G[p])
    nodes,a=dense.fixed(5)
    B=len(z);chunks=(len(nodes)+127)//128
    tmp=cp.empty((B,9,chunks,10))
    out=cp.ones((B,20))
    assert z.shape==(B,9)and g.shape==(B,2,3)and g.flags.c_contiguous
    first((B*9*chunks,),(128,),(z,g,nodes,a,np.int32(len(nodes)),np.int32(chunks),tmp))
    last(((B+63)//64,),(64,),(z,g,tmp,np.int32(B),np.int32(chunks),out,np.float64(0.)))
    return out.get()


def focus(x,p):
    # Same two dense evaluations and BFD constraint as r3_physical.full_gpu.
    pace(cp);y=full(x,p)
    a,b,c=y[:,17:].T
    diff=np.where((a<.1)&(c>1.e-10),np.clip(-b/np.maximum(c,1.e-10),-3.,3.),0.)
    z=x.get() if isinstance(x,cp.ndarray)else x.copy()
    n,m=G[p,1].T;A=np.ones(len(p));r=np.zeros(len(p))
    for j,(n1,n2)in enumerate(((1.,n),(n,1.),(1.,m))):
        r-=.01*z[:,j]*(n2-n1)*A
        A+=10.*z[:,j+3]*r/n2
    margin=A*(100.+z[:,8])+.1*z[:,6]-60.000005
    use=np.maximum(diff,np.minimum(.5,-margin))
    z[:,6]+=10.*np.where(margin>-.50,use,diff)
    pace(cp);w=full(z,p)
    keep=(w[:,17]<.1)&(w[:,19]>1.e-10)&np.isfinite(w).all(axis=1)
    val=w[:,17]*(1.e6/3./400.)
    assert np.all(np.isfinite(z))
    return z,np.where(keep,val,1.e20),np.where(keep,w[:,:17].max(1),1.),keep


def test(tag='r3curvedGpu'):
    cases=read('runs/r3curvedCheck.json')
    assert cases['kernel']==sha256(source().encode()).hexdigest()
    Z=[];P=[]
    for a in cases['cases']:
        x,i,s=load(a['key'])
        x[0]=a['c0']*100.
        if a['sign']<=0.:
            x[1:3]*=.5;x[3]*=.35;x[5]*=.35
        Z.append(x);P.append(i)
    p=np.stack(P);z=np.stack(Z)
    results=[]
    for sz in ((3,3),(5,4)):
        _,u=flow(cp.asarray(z),cp.asarray(G[p]),0,sz,.75,.45,2.2,True)
        a=u.get()
        b=np.stack([h.values(x,G[i],small(*sz))for x,i in zip(z,p)])
        d=np.max(abs(a-b)/(1.+abs(b)))
        print(sz,d)
        assert d<1.e-8
        results.append(float(d))
    y=full(z,p)
    t=[]
    for x,i,row in zip(z,p,y):
        w,e,_=measure(x,i,0,5,0.)
        t.append([abs((w/20.)**2-2500.*row[17]/3.)/(1.+w*w/400.),abs(e-np.max(row[:17]))/(1.+abs(e))])
    print('dense',np.max(t,axis=0))
    assert np.max(t)<1.e-7
    d=dict(jacobian=results,evaluation=np.max(t,axis=0).tolist(),total=len(z),
      source=cases['kernel'],readout=sha256(full_source().encode()).hexdigest(),
      device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':test()

