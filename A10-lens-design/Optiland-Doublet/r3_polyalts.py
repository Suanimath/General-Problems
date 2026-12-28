"""Finish narrow, nonreference boxes outside the global reference proof.
Each other glass pair gets a single polynomial in three physical coordinates.
Use tensor Bernstein coefficients and subdivision for a safe lower bound.
"""
from r3_region import *
from math import lcm
from functools import lru_cache


@lru_cache(None)
def basis(k):
    # x = 2t-1.  Power x^a written in the degree-k Bernstein basis
    # on [0,1]. The common denominator is exact.
    D=lcm(*[comb(k,i)for i in range(k+1)])
    A=np.zeros((k+1,k+1),np.int64)
    for i in range(k+1):
        for a in range(k+1):
            A[i,a]=sum(comb(a,h)*(-1)**(a-h)*2**h*comb(i,h)*(D//comb(k,h))
                           for h in range(min(i,a)+1))
    assert np.max(abs(A))==D and D**3<2**52
    return A,D


def bernstein(result):
    k=result['order'];A,D=basis(k)
    tab=box(0.)
    for (i,j,l),p in zip(result['exponents'],result['bounds']):
        c=A[:,i,None,None]*A[None,:,j,None]*A[None,None,:,l]
        tab+=Interval(*p)*c
    return (tab/(D**3)).l


def children(A,axis):
    v=np.moveaxis(A,axis,0)
    a=[v[0]];b=[v[-1]]
    while len(v)>1:
        v=np.nextafter((v[1:]+v[:-1])*.5,-np.inf)
        a.append(v[0]);b.append(v[-1])
    return [np.moveaxis(np.stack(x),0,axis)for x in (a,list(reversed(b)))]


def check(d,maxdepth=18):
    coeff=bernstein(d)
    tail=float(d['tail'])
    assert 0.<=tail and np.isfinite(coeff).all()
    empty=[];survive=[];records=[];size=0
    stack=[(coeff,0)]
    while stack:
        h,depth=stack.pop()
        size+=1
        lower=float(np.nextafter(h.min()-tail,-np.inf))
        if lower>LIMIT:
            records.append(-1);empty.append(lower)
        elif depth==maxdepth or size>50000 or np.max(h)<LIMIT+tail:
            records.append(-2);survive.append(lower)
        else:
            # The direction choice has no impact on the validity of the test.
            cut=int(np.argmax([np.max(abs(np.diff(h,axis=j)))for j in range(3)]))
            records.append(cut)
            aa,bb=children(h,cut)
            stack.extend([(bb,depth+1),(aa,depth+1)])
    assert 2*(len(empty)+len(survive))==size+1
    return dict(lower=min(empty+survive),cleared=not survive,live=len(survive),discarded=len(empty),
                checks=size,order=d['order'],root_lower=float(np.nextafter(np.min(coeff)-tail,-np.inf)),
                directions=records if size<=1000 else None)


def gain_region(X,L):
    assert len(X)>0 and np.all(X[:,3,0]>0) and np.all(X[:,1,0]>0)
    c=Interval(X[:,0,0],X[:,0,1]);h=Interval(X[:,3,0],X[:,3,1])
    F=Interval(X[:,1,0],X[:,1,1]);q=1./F
    f=Interval(np.maximum(99.,q.l),np.minimum(101.,q.h))
    assert np.all(f.l<=f.h)
    x=c,1./h,f
    mat=np.asarray([rational_solve(L.tolist(),v)for v in np.eye(3)],dtype=object).T
    assert all(isinstance(q,Q) for q in mat.flat)
    assert np.array_equal(mat@np.asarray([[Q(y) for y in row]for row in L],object),np.eye(3,dtype=int))
    def rectangle(center):
        bounds=[]
        for row in mat:
            s=sum((iv.bracket(q)*(p-r)for p,r,q in zip(x,center,row)),box(0.))
            bounds.append([min(s.l),max(s.h)])
        return np.array(bounds)
    init=np.array([.5*(s.l.min()+s.h.max())for s in x])
    center=init+L@rectangle(init).mean(axis=1)
    spans=rectangle(center)
    extent=np.max(np.abs(spans),axis=1)
    assert np.all(extent>0)
    return center,extent


def initialize(test,pair):
    test.g=G[pair]
    args=[test.X,test.g,pupil()[2],test.nodes]
    # Last two coordinates of the stored prescription are ignored.
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in args)
    n=test.lib.begin2(*[v.ctypes.data for v in args],len(test.nodes))
    assert n==9*len(test.nodes)


def run(source='r3part5',out='r3alt',order=4,skip=0,maxcount=10000,reuse=1):
    iv.REAL=np.float64
    t=time.monotonic()
    meta=read('runs/'+source+'.json')
    target=Path('runs/'+source+'.npz')
    assert meta['sha256']==sha256(target.read_bytes()).hexdigest()
    raw=np.load(target)
    allpairs=catalog()
    indices,X,pairs=[raw[k]for k in ('ids','boxes','pairs')]
    assert np.array_equal(allpairs[indices],pairs)
    assert len(indices)==meta['live']
    L=np.array(read('runs/r3cap3.json')['L'])
    test=Polynomial(order);records=[];filehash=sha256(src(order).encode()).hexdigest()
    for j,id0 in enumerate(np.unique(indices)):
        if j<skip or j>=skip+maxcount:continue
        a=(indices==id0);pair=allpairs[id0]
        boxes=X[a]
        loc,extent=gain_region(boxes,L)
        path=Path('runs/'+out+'_%d_%d.json'%(order,id0))
        spec=dict(id=int(id0),glass=[names[k]for k in pair],boxes=len(boxes),src=filehash,
                  box_hash=sha256(boxes.tobytes()).hexdigest(),threshold=LIMIT)
        if path.exists() and reuse:
            record=read(path)
            assert all(record[k]==v for k,v in spec.items())
            assert record['polynomial']['location']==[[a,a] for a in loc]
            assert record['polynomial']['extent']==extent.tolist()and record['polynomial']['frame']==L.tolist()
            assert check(record['polynomial'])==record['proof']
        else:
            start=time.monotonic()
            initialize(test,pair)
            try:pol=test.get(loc,extent,L)
            except ArithmeticError:
                print('wide',spec,loc,extent);records.append({**spec,'cleared':False});continue
            proof=check(pol)
            record=dict(**spec,polynomial=pol,proof=proof,seconds=time.monotonic()-start)
            path.write_text(json.dumps(record,indent=2)+'\n')
        proof=record['proof'];d=record['polynomial']
        row=dict(**spec,filename=path.name,hash=sha256(path.read_bytes()).hexdigest(),tail=d['tail'],
                  lower=proof['lower'],cleared=proof['cleared'],checks=proof['checks'],seconds=record['seconds'])
        print('check',id0,len(boxes),spec['glass'],proof['lower'],d['tail'],proof['checks'],proof['cleared'],round(time.monotonic()-t,1))
        records.append(row)
    count=sum(r['cleared']for r in records)
    doc=dict(source=source,sha256=meta['sha256'],total=len(records),pruned=count,
             checked_boxes=sum(r['boxes']for r in records),pruned_boxes=sum(r['boxes']for r in records if r['cleared']),
             seconds=time.monotonic()-t,results=records)
    path=Path('runs/'+out+'_%s_%d.json'%(source,order))
    path.write_text(json.dumps(doc,indent=2)+'\n')
    print('done',count,len(records))


if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))

