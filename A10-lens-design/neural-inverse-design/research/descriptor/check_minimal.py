"""LD01r. Finite-aperture check of rank-minimal probes at LD01g inputs."""
from check_section import *
from stencil import nodes
REGIMES_MIN=[('plus',k)for k in [2,3,4,5]]+[('solo',3),('solo',5)]
def cal(label,k):
    return nodes(k,label=='plus')
def test():
    dest=DATA/'LD01r'
    guard=Guard(dest);data={}
    for j,(key,v) in enumerate(read(DATA/'DG32/subset.json').items()):
        p=dest/(key+'.json')
        if not p.exists():
            u=process_time();t=perf_counter()
            row=one(key,v,j,guard,REGIMES_MIN,cal)
            save(p,dict(**row,cpu=process_time()-u,wall=perf_counter()-t))
        data[key]=read(p)
        guard.tick(j+1,16)
        print(j,key,data[key]['cpu'],flush=True)
    summary=aggregate(data)
    summary['rays']=[len(cal(*t))for t in REGIMES_MIN]
    summary['rank_loss']=[sum(r['rank']!=r['columns'] for v in data.values() for r in v['information'][k])for k in summary['models']]
    save(dest/'summary.json',summary)
    for k,v in summary.items():print(k,v)
if __name__=='__main__':test()

