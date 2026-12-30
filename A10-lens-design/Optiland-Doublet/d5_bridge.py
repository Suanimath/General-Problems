"""Connect compact boxes to an existing directed Taylor model.
Coordinates and the linear inverse frame are computed over rationals.
The minimum value bound uses only the fourth-order Taylor coefficients
and error of r3oct4w. No numerical stationarity or uniqueness is assumed.
"""
from d5_domain import *
import r3_oct_proof as old

def physical(key,X,defocus=None):
    c,t,N,M,H,y=fread(key);h=H[1];m=M[1];u=y[1];q=m-1.
    r,k,F,v,z,D=[Interval(a,b)for a,b in X.transpose(1,2,0)]
    def intersect(A,B):
        l=np.maximum(A.l,B.l);h=np.minimum(A.h,B.h)
        assert np.all(l<=h)
        return Interval(l,h)
    assert r.l.min()>0 and z.l.min()>0
    B=h/r
    g=(1.-r)*B/u
    a=(u+F)/q-k
    d=(u-q*k)/m
    x=a-d*v
    T=(1.-z)*B/z
    if x.l.min()>0:T=intersect(T,B*v/x)
    bfd=D*B/z
    df=(D-(z+(1.-z)*d)/F)*B/z
    if defocus is not None:
        S=Interval(*defocus.T)
        df=intersect(df,S*B/x)
        bfd=intersect(bfd,(B+T*d)/F+df)
    y0=box(np.ones(len(X)))
    return [c[0]*y0,c[1]*y0,k/B,t[0]*y0,g,T,df,1./F],bfd,-x/B

def chart(tag='r3oct4w'):
    args=old.proof_inputs(tag)
    T,d,c,q,rad,H,finger,young=args
    f=Q(457,500)
    lengths=[Q(x)*f for x in d['extent']]
    D,E,loss=old.lower(T,d,[f]*8)
    assert all(v>0 for v in old.positive(D))and len(old.positive(D))==8
    eye=[[Q(i==j)for i in range(8)]for j in range(8)]
    inv=[old.rational_solve(D,v)for v in eye]
    assert all([old.dot(t,x)for t in D]==e for e,x in zip(eye,inv))
    harm=old.form(E,[[abs(x)for x in row]for row in inv],E)/4
    assert not any(d['exponents'][0])
    base=Q(d['bounds'][0][0])
    floor=base-harm
    assert floor>Q('0.00430057286')
    M=[[Q(v)for v in row]for row in d['frame']]
    L=[old.rational_solve(list(map(list,zip(*M))),e)for e in eye]
    assert all([old.dot(t,x)for t in zip(*M)]==e for e,x in zip(eye,L))
    # center keeps the first seven coordinates including the original
    # defocus relative to its Gaussian d-line plane and sets f to 101.
    center=young[:7]+[Q(101)]
    return L,lengths,center,dict(source=finger,key=d['key'],factor=str(f),worst_constant=old.lo(base),
        maximal_decrease=old.hi(harm),lower_bound=old.lo(floor),pivots=[old.lo(p)for p in old.positive(D)])
def summarize(tag,d='d5_domain',out=''):
    rec=json.load(open('runs/'+tag+'.json'));s=json.load(open('runs/'+d+'.json'))
    assert rec['inputs']['sha256']==s['sha256']
    key=s['key']
    data=np.load('runs/'+tag+'.npz')
    X=data['boxes']
    assert hashlib.sha256(X.tobytes()).hexdigest()==rec['output']
    A,bfd,c4=physical(key,X,data['ds']if 'ds'in data else None)
    L,lengths,center,evidence=chart()
    assert np.all(G[load(key)[1]]==G[load('r3focus')[1]])
    assert load(key)[2]==10
    residual=[v-iv.bracket(a)for v,a in zip(A,center)]
    rows=[]
    for g,w in zip(L,lengths):
        value=sum(iv.bracket(x)*r for x,r in zip(g,residual))/iv.bracket(w)
        rows.append(np.maximum(abs(value.l),abs(value.h)))
    ratios=np.array(rows).T
    inside=np.all(ratios<=1.,axis=1)
    ext=[[float(w.l.min()),float(w.h.max())]for w in A+[bfd,c4]]
    info=dict(tag=tag,key=key,physical_order=['c1','c2','c3','t1','gap','T','df','f','bfd','c4'],physical=ext,
        shape=[len(X),int(np.sum(inside))],ratios=np.max(ratios,0).tolist(),evidence=evidence)
    print(tag,'inside',info['shape'],'ratios',np.round(info['ratios'],4))
    print('g,T,df,f',np.array(ext[4:8]).round(9),'bound',evidence['lower_bound'])
    if out:Path('runs/'+out+'.json').write_text(json.dumps(info,indent=1)+'\n')
    return info
if __name__=='__main__':summarize(*sys.argv[1:])
