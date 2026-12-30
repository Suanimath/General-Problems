"""Test noncentral values of the new moment chart with independent
Cartesian optical tracing (extended precision, full sphere intersections).
Also evaluate the factored longitudinal colour condition from both sides.
"""
from d5_field import *
from d5_two import encode
LD=np.longdouble
def cast(q):return LD(q.numerator)/LD(q.denominator)
def pre(key):
    e=exact(report(key))
    _,i,_=load(key)
    L=G[i].astype(LD)
    n,m=L
    c1,c2,_,T1,*_=map(cast,e)
    h=1-(n-1)/n*c1*T1
    y=(n-1)*(c2*h-c1)
    return c1,c2,T1,L,h,y
def coords(key,gap,c3,T,F):
    c1,c2,T1,L,h,y=pre(key)
    m=L[1,1]
    B=h[1]+y[1]*gap
    A=B+T*(y[1]-(m-1)*B*c3)/m
    c4=-(F+y[1]-(m-1)*B*c3)/((m-1)*A)
    return np.column_stack([h[1]/B,B*c3,F,-T*c4])
def cartesian(key,x,tgt,nodes):
    # x includes the scalar focus offset in normalized angular coordinates.
    c1,c2,T1,L,h,y=pre(key)
    r,c,F,v,ds=x.T
    m=L[1,1]
    B=h[1]/r;gap=(B-h[1])/y[1];c3=c/B
    d=(y[1]-(m-1)*c)/m
    u=(y[1]+F)/(m-1)-c-v*d
    c4=-u/B;T=v*B/u
    b=B*(1+d*T/B)/F-ds/c4
    # Actual F-C foci and independently evaluated identity after scaling.
    a=h[:,None]+gap*y[:,None]
    M=L[1,:,None]
    C=y[:,None]-(M-1)*a*c3
    H=a+T*C/M
    Z=C+(M-1)*c4*H
    focus=-H/Z
    val=(focus[2]-focus[0])
    sr=y[:,None]*B/a
    A=(y[1]+F)/(m-1)
    D=(sr-(M-1)*c)/M
    dev=D-d
    lam=A-(y[1]+c)/m
    m1=L[1,0]-L[1,2]
    first=(sr[0]-sr[2])/m1
    Q=(d+dev[0]+dev[2])*lam-dev[0]*dev[2]*(1-v)
    E=-Z*B/a
    force=(first-A-Q*T/B)*B*m1/(E[0]*E[2])
    err=abs(force+val)
    # Full meridional & skew intercepts. Standard ray-vector operations
    # directly on each sphere incl the final surface.
    fields=np.repeat(np.array([0,1,2]),len(nodes)*3)
    colors=np.tile(np.repeat(np.arange(3),len(nodes)),3)
    nr=len(fields)
    xy=np.tile(nodes,(9,1)).astype(LD)
    theta=fields*np.arctan(LD(1))/30
    base=np.vstack([np.zeros(nr,LD),np.sin(theta),np.cos(theta)]).T
    direction=np.broadcast_to(base[None],(len(x),nr,3)).copy()
    xy0=np.broadcast_to(xy[None]*LD(6.25),(len(x),nr,2)).copy()
    O=[1.,L[0,colors],1.,L[1,colors],1.]
    valid=np.ones((len(x),nr),bool)
    for j,(curve,dist) in enumerate(zip([c1,c2,c3,c4],[T1,gap,T,b])):
        c=np.broadcast_to(curve,(len(x),))[:,None]
        w=np.broadcast_to(dist,(len(x),))[:,None]
        dot=np.sum(direction[:,:,:2]*xy0,axis=-1)
        q=direction[:,:,2]-c*dot
        r2=np.sum(xy0*xy0,axis=-1)
        dd=q*q-r2*c*c
        valid&=(dd>0)&(q>0)
        step=r2*c/(q+np.sqrt(np.maximum(dd,0.)))
        hit=xy0+step[:,:,None]*direction[:,:,:2]
        z=step*direction[:,:,2]
        normal=np.concatenate([-c[:,:,None]*hit,(1-c*z)[:,:,None]],axis=-1)
        ci=np.sum(direction*normal,axis=-1)
        eta=O[j]/O[j+1]
        ct=1.-eta*eta*(1.-ci*ci)
        valid&=(ct>0)
        k=np.sqrt(np.maximum(ct,0.))-eta*ci
        direction=direction*np.asarray(eta)[...,None]+k[:,:,None]*normal
        valid&=(direction[:,:,2]>0)
        xy0=hit+((w-z)/direction[:,:,2])[:,:,None]*direction[:,:,:2]
    xy0[:,:,1]-=np.sin(theta)/F[:,None]
    return -c4[:,None,None]*xy0,valid,float(max(err)),[float(np.max(abs(v)))for v in (force-val,force+val)]
def compare(tag='d5_compare',dom='d5_domain',N='196'):
    d=json.load(open('runs/'+dom+'.json'));key=d['key'];t0=time.monotonic();N=int(N)
    h=AX(dom,assemble()+Path('d5_compare.cu').read_text())
    kernel=h.module.get_function('inspect5')
    p=selected(16)
    beam=cp.asarray(np.vstack([rays(key,16,k)for k in range(3)]))
    rng=np.random.default_rng(512737)
    cen=coords(key,rng.uniform(.23,2.8,N),rng.uniform(.041,.047,N),rng.uniform(29.,60.,N),1./rng.uniform(99.,101.,N))
    cen=np.column_stack([cen,rng.uniform(-.004,.004,N)]).astype(float)
    cen[0,:4]=h.point[:4]
    report0=[]
    for f in [0.,1.e-5,.1,1.]:
        spread=f*np.array([.007,.00043,.000078,.015,.0003])
        box=cen[:,:,None]+spread[None,:,None]*[-1.,1.]
        X=np.concatenate([box[:,:4],np.zeros((len(box),2,2))],1)
        X[:,:,0]=np.maximum(X[:,:,0],h.arr[:,:,0]);X[:,:,1]=np.minimum(X[:,:,1],h.arr[:,:,1])
        # f variable is the power; keep the sampling region inside the rule.
        box[:,:4]=X[:,:4]
        target=cp.empty((N,len(beam),2,7,2))
        status=cp.empty((N,len(beam)),cp.int32)
        pace(cp)
        kernel((((N*len(beam))+63)//64,),(64,),(h.tab,cp.asarray(X),np.int32(N),cp.asarray(np.ascontiguousarray(box[:,4])),beam,np.int32(len(beam)),target,status))
        status=status.get();data=target.get()
        assert (status==1).all()
        mid=box[:,:,0]+.5*(box[:,:,1]-box[:,:,0])
        rad=np.nextafter(np.max(np.abs(box-mid[:,:,None]),axis=-1),np.inf)
        peak=0;assertions=0;maxfrac=0;ext=0;check=[]
        for which in ([0] if f==0 else [0,1,2]):
            xy=p[:,[0,2]] if which==1 else p[:,[1,3]]
            xx=mid if which==0 else (box[:,:,which-1] if which==1 else rng.uniform(box[:,:,0],box[:,:,1]))
            y,ok,e,comp=cartesian(key,xx.astype(LD),None,xy)
            assert ok.all()
            delta=(xx.astype(LD)-mid)
            fr=delta[:,:4]/np.where(rad[:,:4]>1.e-300,rad[:,:4],1.)
            xxm=np.column_stack([np.ones(N,LD),fr,delta[:,4],np.ones(N,LD)])
            vals=data.astype(LD)*xxm[:,None,None,:,None]
            hi=vals.max(-1).sum(-1);lo=vals.min(-1).sum(-1)
            gap=np.maximum(y-hi,lo-y)
            peak=max(peak,float(gap.max()))
            maxfrac=max(maxfrac,float(np.max(abs(y-(hi+lo)/2)/np.maximum((hi-lo)/2,1.e-27))))
            ext=max(ext,e);assertions+=int(y.size);check.append(comp)
        print(f,assertions,peak,maxfrac,ext,check[0],flush=True)
        assert peak<5.e-16 and ext<1.e-10
        report0.append(dict(scale=f,components=assertions,max_excess=peak,max_ratio=maxfrac,color_err=ext,check=check))
    info=dict(domain=dom,device=h.init(tag)['device'],precision=int(np.finfo(LD).nmant)+1,seed=512737,batches=report0,elapsed=time.monotonic()-t0)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':compare(*sys.argv[1:])
