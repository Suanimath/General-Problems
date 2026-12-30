"""Test the maximum F-C focus difference available on the relaxed
positive-height triangle. Four-term separable sign test in integers.
No rounding of either glass or the corner is used in the decision.
"""
from d5_focuslaw import *
from math import lcm,gcd
def integers(a):
    scale=lcm(*(v.denominator for v in a))
    v=[c.numerator*(scale//c.denominator)for c in a]
    g=gcd(*v)
    return [x//g for x in v]
def run(tag='d5_corner',src='d5_focuslaw',rev='d5_reverse'):
    t=time.monotonic()
    path=Path('runs/'+src+'.json')
    data=json.loads(path.read_text())
    rr=json.loads(Path('runs/'+rev+'.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rr['digest']
    assert min(rr['positive_denominator_mm'],rr['negative_denominator_mm'])>.1
    assert data['denominator'][0]>0
    assert data['catalog']==hashlib.sha256(np.ascontiguousarray(G[unique],'<f8').tobytes()).hexdigest()
    u,z,B,k,_=map(Q,data['inputs']);A=B+k*z
    s3=(u-z)/B;s4=(1+z)/A
    delta=1-B;eps=Q('.100000001')/99
    def fv(j):
        F0,n,C0=map(Q,G[j])
        return (n-1)/(F0-C0)
    ix=sorted(map(int,unique),key=fv);N=len(ix)
    assert N==1501 and all(fv(i)<fv(j)for i,j in zip(ix,ix[1:]))
    front=[];rear=[]
    for j in ix:
        F0,n,C0=map(Q,G[j]);s=n-1
        r=Q('18.11')*s/n;w=delta*r/(B*r-delta)
        eta=(w-s)*B
        T=[];v=[]
        for m in F0,C0:
            d=(m-n)/(s*m);q=(m-1)/s
            U=(B+d*(eta-1/q)/(1-d*w))/u
            v.append(U)
            K=k*n/m;p=q*s3;b=q*s4
            T.append((1-K*p,K,p+b-K*p*b,K*b-1))
        front.append(integers([v[0]*v[1],v[0],v[1],Q(1)]))
        a,b,c,d=T[0];p,q,y,g=T[1]
        # denominators at positive-height front designs are positive.
        rear.append(integers([(a+eps*c)*y-c*p,(a+eps*c)*g-c*q,
            (b+eps*d)*y-d*p,(b+eps*d)*g-d*q]))
    mask=np.zeros((N,N),np.uint8);ties=0
    for i,(a,b,c,d)in enumerate(front):
        v=[a*u0+b*u1+c*u2+d*u3 for u0,u1,u2,u3 in rear[i+1:]]
        ties+=v.count(0);mask[i,i+1:]=[x>=0 for x in v]
    inside=int(sum(map(int,mask.sum(axis=1))))
    chol=load('d5_bestApex')[1]
    assert mask[ix.index(int(chol[0])),ix.index(int(chol[1]))]
    f=Path('runs/'+tag+'.npz')
    np.savez_compressed(f,order=np.array(ix,dtype=np.int32),mask=mask)
    res=dict(src=src,rev=rev,records=N,pairs=N*(N-1)//2,excluded=N*(N-1)//2-inside,
        kept=inside,ties=ties,lower=str(-eps),rank_bound=4,
        data=hashlib.sha256(f.read_bytes()).hexdigest(),
        ids=hashlib.sha256(np.array(ix,dtype=np.int32).tobytes()).hexdigest(),
        mask=hashlib.sha256(mask.tobytes()).hexdigest(),
        left=int(np.max([v.bit_length() for r in front for v in r])),
        right=int(np.max([v.bit_length() for r in rear for v in r])),
        elapsed=time.monotonic()-t)
    print('integer corner',N,inside,res['excluded'],ties,res['left'],res['right'],res['elapsed'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(res,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
