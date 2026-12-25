"""J05. Restrict all new searches to glasses which the original code can trace."""
from rounding import *

@lru_cache(maxsize=1)
def table():
    t=catalog()
    names=read(DATA/'J05/eligible.json')
    require(len(names)==563 and set(t)-set(names)=={'SF6','L-BAL35P'},'catalog audit')
    return {name:t[name] for name in names}

def corrective():
    root=DATA/'J05'
    guard=Guard(root)
    t=table()
    x=np.array(read(DATA/'J03/nearest_3_260.json')['relaxed'])
    g,n=nearest(x,t)
    print(g)
    opts={}
    dest=root/'repair.json'
    if dest.exists():opts=read(dest)
    for tag,v in (('plain',np.r_[x[:19],n]),('transport',transport(x,n,True))):
        if tag in opts:continue
        s=solve(v,maxcall=150,guard=guard)
        opts[tag]=dict(**s,start=v,glasses=g)
        print(tag,s.get('J'),s.get('rms_um'),s.get('min_forward'),s.get('issue'),flush=True)
        save(dest,opts)
        guard.tick(len(opts),2)
if __name__=='__main__':corrective()

