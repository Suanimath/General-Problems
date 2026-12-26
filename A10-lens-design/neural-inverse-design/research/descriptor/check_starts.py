"""LD01j. Algebraic identities only, on a dummy random bank. No selection."""
from half_starts import *
def dummy(seed):
    rng=np.random.default_rng(seed)
    return dict(seed=seed,first=[dict(index=i+1,after=dict(ids=rng.integers(0,120,6).tolist(),
                                    F=rng.random())) for i in range(25)])
def case(seed,fix):
    a=dummy(seed)
    z,g,c,p,k,i=generate(a,10,fix)
    require(len(z)>100 and np.isfinite(p).all() and np.isfinite(c).all(),'coverage')
    if fix:
        bank=set(tuple(row['after']['ids'])for row in a['first'])
        require(all(tuple(v) in bank for v in g),'fixed glass changed')
    for x,t in zip(z,g):
        require(inside(unpack(x,True)),'box')
        actual(x,t)
    lens=[]
    for x in z[:50]:
        f,b,e=parax(x)
        n=np.r_[1.,full_indices(x)[0]]
        petz=-np.diff(1./n)[CURVED]@x[:10]*.01
        lens.append((f-CODE_F,b-x[18],petz-(petzval(hm.half(x))+petzval(hm.half(x,True)))))
    diff=np.max(abs(np.asarray(lens)),axis=0)
    require(np.max(diff)<1.e-9 and np.max(abs(c[:,0]))<1.e-10,'Gaussian invariants')
    return dict(seed=seed,fixed=fix,ids=i,groups=np.bincount(k,minlength=4),errors=diff,
                d_error=np.max(abs(c[:,0])),algebraic_count=2**10)
def main():
    root=DATA/'LD01j';guard=Guard(root)
    rows=[]
    for fix in (False,True):
        rows.append(case(26122607,fix))
        guard.tick(0,1)
    save(root/'verify.json',rows)
    for r in rows:print(r['fixed'],r['groups'],r['errors'],r['d_error'])
if __name__=='__main__':main()

