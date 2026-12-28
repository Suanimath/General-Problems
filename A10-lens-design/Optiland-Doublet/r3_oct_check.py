"""Check the 8D series against a long-double Cartesian propagation without
using Taylor operators. The check is numerical, not a proof of containment."""
from r3_oct_proof import proof_inputs,bound
from r3_polycheck import *
from r3_stationary import exact


class Chart(Oracle):
    def run(self,g,z):
        c0,c1,c,t,air,u,delta,f=z
        a=LD(1);v=LD(0)
        x=self.x;p=self.p
        n,m=g.astype(LD)
        media=[1,n[None,:,None],1,m[None,:,None],1]
        for j,k in enumerate((c0,c1,c)):
            i=media[j];o=media[j+1]
            def d(y):return y if type(y)==int else y[0,1,0]
            v-=(d(o)-d(i))*k*a
            gap=(t,air,u)[j]
            a+=v*gap/d(o)
            y,h,p=step(x,p,i,o,k)
            x=y+scale((gap-h)/pz(p,o),p)
        k=-(v+1/f)/((m[1]-1)*a)
        y,h,p=step(x,p,media[3],1,k)
        x=y+scale((a*f+delta-h)/pz(p,1),p)
        x=x-np.sum(x*self.w,axis=(1,2),keepdims=True)/3
        return np.sum(self.w*x*x)*2500/9


def run(tag):
    T=Chart()
    assert np.finfo(LD).nmant>=63
    rng=np.random.default_rng(295577)
    pr=read('runs/'+tag+'_proof.json')
    args=proof_inputs(tag)
    d=args[1];A,B=map(Q,pr['alpha'])
    assert pr==bound(args,A,B)
    L=np.array(d['frame'],dtype=LD)
    w=np.array(d['extent'],dtype=LD)
    g=np.array(d['glass'],dtype=LD)
    z0=np.array(T.z[:7]+[LD(101)])
    Z=np.array(d['exponents'])
    CC=np.array(d['bounds'],dtype=LD)
    alpha=np.array([ld(A)]*7+[ld(B)])
    c=np.array(list(itertools.product([-1,1],repeat=8)),dtype=LD)
    face=c[:,:7][::2]
    corners=np.vstack((np.c_[face,np.zeros(128)],np.c_[face,-np.ones(128)]))*alpha
    random=rng.uniform(-1.,1.,(72,8))*LD(10.)**rng.uniform(-4.,0.,(72,1))
    points=np.vstack((c,corners,np.eye(8),-np.eye(8),random,np.zeros(8)))
    base=T.run(g,z0);excess=[];err=[];gaps=[]
    for h,t in enumerate(points):
        y=T.run(g,z0+L@(w*t))
        value=CC*np.prod(t[None,:]**Z,axis=1)[:,None]
        tail=LD(d['tail'])*max(abs(t))**(d['degree']+1)
        for j,target in [(0,y),(1,y-base)]:
            if j and not np.any(t):continue
            l=np.sum(value[j:].min(1))-tail
            u=np.sum(value[j:].max(1))+tail
            err.append(abs(.5*(l+u)-target))
            gap=max(l-target,target-u)
            assert gap<LD('3.e-15'),(h,target,l,u,gap)
            excess.append(gap)
        if 256<=h<512:
            gaps.append(y-base)
            assert y>base
    out=dict(origin=tag,proof=pr['file_sha256'],vertices=256,valid_box_vertices=256,
             tested=len(points),precision=np.finfo(LD).nmant+1,center=float(base),
             max_error=float(max(err)),largest_excess=float(max(excess)),smallest_corner_gap=float(min(gaps)))
    print(out)
    Path('runs/'+tag+'_check.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg)

