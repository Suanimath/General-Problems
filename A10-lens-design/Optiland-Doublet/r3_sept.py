"""Apply two certified thirteen-point seventh-order pupil rules to real optics."""
import r3_cubature as cb
from r3_shell import *
from math import comb


def rule(k):
    assert k in (5,6)
    rows=read('runs/r3exists7.json')['tests']
    row=next(r for r in rows if r['k']==k)
    n=row['m']+k
    x=np.array(row['x']);t=x[:n];w=x[n:2*n];v=np.r_[x[2*n:],np.zeros(n-k)]
    b=np.array([ray for r,u,z in zip(t,v,w)for ray in cb.pair(r,u,z)])
    assert b.shape==(13,3)
    return cb.rule(4)[0],b


def inferred(b):
    x,y,w=b.T;t=x*x+y*y
    def moment(i,j):return comb(j,j//2)/2**j/(1+i+j//2)if not j%2 else 0.
    def diff(i,j):return abs((t**i*y**j)@w-moment(i,j))
    errors=[max(diff(i,h-i)for i in range(h+1))for h in range(15)]
    assert max(errors[:8])<1.e-14
    return errors


def normal(x,g,both):
    a,b=both
    u=canonical(values(x,g,a)[:1],a)
    v=canonical(values(x,g,b)[1:],b)
    p=np.vstack((u,v))*1000.
    return p.T@p


def run(tag='r3sept'):
    doc=dict(cases=[],tests=[])
    references=[]
    for rec in read('runs/r3lastangle.json'):
        key=rec['key']
        x,p,s=load(key)
        assert s==10
        ref=cb.normal(x,G[p],None)
        assert abs(ref[0,0]/400.-report(key)['score'])<1.e-10
        references.append((key,x,G[p],ref))
    for k in (4,5,6):
        a,b=cb.rule(4)if k==4 else rule(k)
        err=inferred(b)
        ray=int((len(a)+2*len(b))*3)
        rows=[]
        for key,x,g,ref in references:
            B=normal(x,g,(a,b))
            h=np.sqrt(np.diag(ref))
            diff=abs(B-ref)/h[:,None]/h[None,:]
            rows.append([float(diff[0,0]),float(diff[1:,0].max()),float(diff.max())])
            doc['cases'].append(dict(key=key,k=k,exact=ref[0,0]/400.,value=B[0,0]/400.,relative=rows[-1]))
        u=dict(k=k,slots=ray,nodes=b.tolist(),max_polynomial_by_degree=err,
           median=np.median(rows,axis=0).tolist(),maximum=np.max(rows,axis=0).tolist(),count=len(rows))
        doc['tests'].append(u)
        print(k,ray,u['median'],u['maximum'],max(err[:8]))
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

