"""Independent real long-double propagation compared with directed cubic
and higher-order polynomials. Compare both image value and increments."""
from r3_polyalts import *
from r3_skew import step,pz,scale
from r3_hinge_check import LD


def ld(x):return LD(x.numerator)/LD(x.denominator)


class Oracle:
    def __init__(self):
        q=pupil()[0].astype(LD)
        self.w=q[None,None,:,2,None]
        self.x=LD('6.25')*q[None,None,:,:2]
        f=np.arange(3,dtype=LD)*np.arccos(LD(-1))/120
        self.p=np.stack((0.*f,np.sin(f)),axis=1)[:,None,None,:]
        self.z=[ld(q)for q in exact(report('r3focus'))]
    def run(self,g,c,u,f):
        n,m=g.astype(LD)
        a=LD(1);v=LD(0)
        c0,c1,_,t,r=self.z[:5]
        x=self.x;p=self.p
        media=[1,n[None,:,None],1,m[None,:,None],1]
        for j,k in enumerate((c0,c1,c)):
            i=media[j];o=media[j+1]
            def d(y):return y if type(y)==int else y[0,1,0]
            v-=(d(o)-d(i))*k*a
            z=(t,r,u)[j]
            a+=v*z/d(o)
            y,h,p=step(x,p,i,o,k)
            x=y+scale((z-h)/pz(p,o),p)
        k=-(v+1/f)/((m[1]-1)*a)
        y,h,p=step(x,p,media[3],1,k)
        slope=scale(1/pz(p,1),p)
        x=y+scale(a*f-h,slope)
        def mean(x):return np.sum(x*self.w,axis=(1,2),keepdims=True)/3
        x=x-mean(x)
        slope=slope-mean(slope)
        focus=-np.sum(self.w*x*slope)/np.sum(self.w*slope*slope)
        value=x+focus*slope
        return np.sum(self.w*value*value)*2500/9


def verify(oracle,g,origin,doc,rng,number=16):
    L=np.array(doc['frame'],dtype=LD)
    w=np.array(doc['extent'],dtype=LD)
    powers=np.array(doc['exponents'])
    C=np.array(doc['bounds'],dtype=LD)
    corners=np.array(list(itertools.product([-1,1],repeat=3)))
    points=np.vstack((np.zeros(3),corners,.25*corners,rng.uniform(-1.,1.,(number,3)))).astype(LD)
    ref=[];sizes=[]
    center=oracle.run(g,*origin)
    for t in points:
        x=np.asarray(origin)+L@(t*w)
        target=oracle.run(g,*x)
        r=np.prod(t[None,:]**powers,axis=-1)
        value=C*r[:,None]
        allowance=LD(doc['tail'])*max(abs(t))**(doc['order']+1)
        for first,amount in ((0,target),(1,target-center)):
            if not np.any(t) and first:continue
            a=np.sum(np.min(value[first:],axis=1))-allowance
            b=np.sum(np.max(value[first:],axis=1))+allowance
            # Diagnostic only. Long-double roundoff especially affects
            # differences from nearly identical nonzero scores.
            gap=max(a-amount,amount-b)
            assert gap<3.e-15,(x,amount,a,b,gap)
            ref.append(float(gap));sizes.append(float(abs(amount-.5*(a+b))))
    return dict(count=len(points),center=float(center),largest_polynomial_error=max(sizes),signed_excess=max(ref))


def run(tag='r3polycheck',alts=('r3part5','r3part5_8','r3part8_10'),series='r3alt'):
    rng=np.random.default_rng(947132);test=Oracle()
    p=catalog();results=[]
    for q in ('r3poly4','r3poly6'):
        doc=read('runs/'+q+'.json');z=test.z;g=G[load('r3focus')[1]]
        a=verify(test,g,[z[2],z[5],LD(101)],doc,rng,48)
        print(q,a)
        results.append(dict(key=q,**a))
    for tag0 in alts:
        table=read('runs/'+series+'_'+tag0+'_4.json')['results']
        if Path('runs/'+series+'_'+tag0+'_6.json').exists():
            table+=read('runs/'+series+'_'+tag0+'_6.json')['results']
        for r in table:
            if not r['cleared']:continue
            data=read('runs/'+r['filename'])
            doc=data['polynomial']
            coord=np.array(doc['location'],dtype=LD)
            assert np.array_equal(coord[:,0],coord[:,1])
            a=verify(test,G[p[data['id']]],coord[:,0],doc,rng,4)
            assert a['center']>=r['lower']-2.e-13
            print(r['filename'],a)
            results.append(dict(key=r['filename'],**a))
    out=dict(samples=sum(a['count']for a in results),largest_excess=max(a['signed_excess']for a in results),
             mantissa=np.finfo(LD).nmant+1,tests=results)
    print(out['samples'],out['largest_excess'])
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:run(sys.argv[1],sys.argv[3:],sys.argv[2])

