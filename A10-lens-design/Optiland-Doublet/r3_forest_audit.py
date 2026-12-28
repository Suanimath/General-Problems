"""An arithmetic and bookkeeping audit of the rear-group elimination.
Replay root partitions, indices and surviving boxes, verify exact containment
after the nonlinear inverse-thickness change, and replay the Bernstein tests
using integers and fractions (no floating matrix inverse). This checker does
not implement a second interval-Snell kernel.
"""
from r3_polyalts import *
from r3_catcheck import setup,scan
from fractions import Fraction
from functools import lru_cache

ROOT=Path('runs')


def checksum(p):return sha256(Path(p).read_bytes()).hexdigest()


def manifest():
    # Must use the same Python environment as the CUDA compiler drivers.
    from r3_fold import folded_source
    sources=('r3_fold.py','r3_forest.py','r3_hinge.py','r3_skewbox.py','r3_conic.py',
             'r3_box.cu','r3_exit.cu','r3_hinge.cu','r3_affbox.cu','r3_conic.cu',
             'r3_tighten.cu','r3_skewbox.cu','r3_fold.cu')
    content=folded_source(1)
    doc=dict(generated=sha256(content.encode()).hexdigest(),inputs={k:checksum(k)for k in sources})
    print(doc['generated'])
    assert read(ROOT/'r3refcat.json')['kernel_hash']==doc['generated']
    (ROOT/'r3kernels.json').write_text(json.dumps(doc,indent=2)+'\n')


def test_kernel(need=True):
    k=ROOT/'r3kernels.json'
    if not need and not k.exists():return None
    d=read(k)
    for p,h in d['inputs'].items():assert checksum(p)==h
    return d['generated']


@lru_cache(None)
def inverse(L):
    # Adjugate of the upper triangular change of coordinates.
    (a,b,c),(r,d,e),(s,h,f)=[[Fraction(t)for t in row]for row in L]
    assert r==s==h==0 and a*d*f!=0
    o=Q(0)
    V=[[1/a,-b/(d*a),(b*e-d*c)/(a*d*f)],[o,1/d,-e/(d*f)],[o,o,1/f]]
    assert np.array_equal(np.array(V)@np.array([[Q(y)for y in row]for row in L]),np.eye(3,dtype=int))
    return V


def included(X,pol,center=None):
    frame=pol['frame'];inv=inverse(tuple(tuple(v)for v in frame))
    if center is None:
        assert all(u==v for u,v in pol['location'])
        center=[Q(u)for u,v in pol['location']]
    width=list(map(Q,pol['extent']))
    assert min(width)>0
    closest=[Q(0)]*3
    for col in X:
        a,b=map(Q,col[0]);F,T=map(Q,col[1]);l,u=map(Q,col[3])
        assert a<=b and 0<F<=T and 0<l<=u
        x=((a,b),(1/u,1/l),(max(Q(99),1/T),min(Q(101),1/F)))
        assert x[-1][0]<=x[-1][1]
        dx=[(lo-o,hi-o)for (lo,hi),o in zip(x,center)]
        for j,w in enumerate(width):
            left=Q(0);right=Q(0)
            for i,q in enumerate(inv[j]):
                if q:
                    left+=q*dx[i][int(q<0)]
                    right+=q*dx[i][int(q>0)]
            assert -w<=left<=right<=w,(j,left,right,w)
            closest[j]=max(closest[j],-left,right)
    return [float(closest[j]/v)for j,v in enumerate(width)]


@lru_cache(None)
def integer_basis(k):
    # Direct degree elevation of (t-(1-t))^j on [0,1].
    D=lcm(*[comb(k,i)for i in range(k+1)])
    A=[[sum((-1)**(j-r)*comb(j,r)*comb(k-j,i-r)
             for r in range(max(0,i+j-k),min(i,j)+1))*(D//comb(k,i))
              for j in range(k+1)]for i in range(k+1)]
    return np.array(A,dtype=object),D


def bound(p,log):
    k=p['order'];A,D=integer_basis(k)
    N=comb(3+k,3)
    exponent=p['exponents'];values=p['bounds']
    assert len(exponent)==len(values)==N and len(set(map(tuple,exponent)))==N
    d=max(float(u).as_integer_ratio()[1]for v in values for u in v)
    lower=np.zeros((1+k,)*3,dtype=object)
    for (a,b,c),(x,y)in zip(exponent,values):
        assert a+b+c<=k and min(a,b,c)>=0 and x<=y
        L,H=Q(x)*d,Q(y)*d
        assert L.denominator==H.denominator==1
        B=A[:,a,None,None]*A[None,:,b,None]*A[None,None,:,c]
        lower+=np.where(B>=0,B*int(L),B*int(H))
    total=d*D**3
    tail=Q(p['tail'])
    assert tail>=0 and Q(log['root_lower'])<=Q(lower.min(),total)-tail
    assert log['cleared'] and log['directions']is not None
    stack=[(lower,total)]
    keep=[]
    for v in log['directions']:
        L,d=stack.pop()
        if v==-1:
            b=Q(L.min(),d)-tail
            assert b>Q(LIMIT)
            keep.append(b)
        else:
            assert 0<=v<3
            T=np.moveaxis(L,v,0)
            # Exact midpoint subdivision. At degree j scale every
            # coefficient by 2^k, so both children have integer nets.
            left=[];right=[]
            for j in range(k+1):
                left.append(T[0]*2**(k-j));right.append(T[-1]*2**(k-j))
                if j<k:T=T[1:]+T[:-1]
            for net in (right[::-1],left):
                stack.append((np.moveaxis(np.stack(net),0,v),d*2**k))
    assert not stack and len(keep)==log['discarded'] and len(keep)*2-1==log['checks']
    assert min(keep)>=Q(log['lower'])
    return lo(min(keep)),len(keep)


def review(label,series,need):
    info=read(ROOT/(label+'.json'))
    raw=ROOT/(label+'.npz')
    assert info['sha256']==checksum(raw)
    aggregate=np.load(raw)
    P,r,nodes,keys=setup(1)
    assert r==info['refid'] and info['hashes']==keys and info['threshold']==LIMIT
    assert info['universe']==len(P)==len(unique)*(len(unique)-1)//2
    allgroups=np.zeros(len(P),np.int8)
    ref=np.array([r],dtype=np.int64)
    i,X,A=scan('r3refcat',P,r,ref,nodes,keys)
    assert np.all(i==r)
    allgroups[r]=1;hashcode=A['kernel']
    full=bool(info['covered'])
    actual=test_kernel(need or full)
    if actual:assert actual==hashcode
    meta=read(ROOT/'r3regionref.json');p=read(ROOT/'r3poly6.json')
    assert p['src']==sha256(src(6).encode()).hexdigest()
    assert meta['hash']==checksum(ROOT/'r3poly6.json')
    assert A['file_hash']==meta['covers'][0]['file_hash']
    assert meta['material_index']==P[r].tolist()
    q=exact(report('r3focus'))
    tested=included(X,p,[q[2],q[5],Q(101)])
    bundle=read(ROOT/'r3frontbox.json')
    assert bundle['sha256']==checksum(ROOT/'r3frontbox.npz')
    print('reference',r,len(i),tested,meta['gain_interval'])
    start,end,step=info['first'],info['end'],info['stride']
    assert start>=0 and end<=step and end-start==len(info['documents'])
    offset=0;ix=aggregate['ids'];boxes=aggregate['boxes']
    assert np.array_equal(P[ix],aggregate['pairs'])
    tally={a:0 for a in ('roots','forks','pruned','live','checks','slots')}
    for j,old in enumerate(info['documents']):
        root=np.arange(start+j,len(P),step,dtype=np.int64)
        root=root[root!=r]
        assert not allgroups[root].any()
        allgroups[root]+=1
        ids,X,record=scan(old['tag'],P,r,root,nodes,keys)
        assert record==old and record['kernel']==hashcode
        assert np.array_equal(ix[offset:offset+len(ids)],ids)
        assert np.array_equal(boxes[offset:offset+len(X)],X)
        for a in tally:tally[a]+=record[a]
        offset+=len(ids)
    assert all(v==info[k]for k,v in tally.items())
    assert np.all(allgroups<=1)and (bool(allgroups.all())==full)
    assert tally['live']==offset==len(ix)and tally['roots']+1==int(allgroups.sum())
    assert tally['forks']+tally['roots']==tally['live']+tally['pruned']
    print('branches',tally)
    assert len(np.unique(ix))==info['unresolved_pairs']
    summaries=[]
    for k in (4,6):
        path=ROOT/(series+'_'+label+'_'+str(k)+'.json')
        if path.exists():
            data=read(path)
            assert data['source']==label and data['sha256']==info['sha256']
            summaries.extend(data['results'])
    assert set(v['id']for v in summaries)==set(ix.tolist())
    checked=[]
    for k in np.unique(ix):
        [row]=[v for v in summaries if v['id']==k and v['cleared']]
        path=ROOT/row['filename'];pair=read(path)
        assert checksum(path)==row['hash']
        X=boxes[ix==k];D=pair['polynomial']
        assert len(X)==pair['boxes']==row['boxes']and k==pair['id']
        assert pair['glass']==[names[w]for w in P[k]]
        assert pair['src']==sha256(src(D['order']).encode()).hexdigest()
        assert pair['box_hash']==sha256(X.tobytes()).hexdigest()
        assert pair['threshold']==LIMIT
        width=included(X,D)
        b,t=bound(D,pair['proof'])
        print('integral',k,len(X),b,t,width)
        checked.append(dict(id=int(k),spectra=pair['glass'],boxes=len(X),net_leaves=t,degree=D['order'],
                    enclosure_fraction=width,control_minimum=b,file=path.name,hash=row['hash']))
    assert sum(t['boxes']for t in checked)==tally['live']
    return dict(label=label,series=series,complete=full,restrictions='first two radii, first thickness, gap, front tangent stop',
         materials=len(unique),distinct_opposite_order=len(P),reference=dict(**A,coverage=tested,
         gain_interval=meta['gain_interval'],minimum_interval=meta['minimum_interval'],region=checksum(ROOT/'r3regionref.json')),
         threshold=LIMIT,selected=info['sha256'],branch_log=checksum(raw.with_suffix('.json')),**tally,
         polynomial_pairs=len(checked),polynomial_boxes=sum(u['net_leaves'] for u in checked),
         weakest_polynomial=min([row['control_minimum']for row in checked],default=None),
         kernel=hashcode,polycheck=checked)


def run(label='r3fixedset0_24',series='r3exact',out='r3enclosed24',require=0):
    iv.REAL=np.float64
    q=review(label,series,int(require))
    print({k:v for k,v in q.items()if k not in ('polycheck','reference')})
    (ROOT/(out+'.json')).write_text(json.dumps(q,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1:2]==['source']:manifest()
    else:run(*sys.argv[1:])

