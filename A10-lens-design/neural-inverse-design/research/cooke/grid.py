"""C10. Tune every solver family on the public development split only."""
from develop import *
from paths import extended
FAMILIES={
 'full':['FFF'],
 'wavelength':['WWWW'],
 'rings':['HHHHHH','HHHHF','HHHWW','HHWF','HHWWW'],
 'two_level':['TTTTTFF','TTTTTTTWW','TTTTTTTTTWW','TTTTTTTTTTTTW','TTTTTTTTTTTF'],
 'ring_mixed':['TTTTTHHHH','TTTTTTTHHH','TTTTTTTTTHH','TTTTTTTTW','TTTTHHHW'],
 'loosely_matched':['IIIIIWW','IIIIIIIIIWW','IIIIIHHHH','IIIIIIIIIIIF','IIIIHHHW'],
 'circular':['UUUUUWW','UUUUUUUUUWW','UUUUUHHHH','UUUUUUUUUUUF','UUUUHHHW'],
 'no_fifth':['TTTTTZZZZZ','TTTTTTTZZZZ','TTTTTTTTTZZZ','TTTZZZZW','TTTTTTZZZW'],
 'eight_nodes':['QQQQQQQQQ','QQQQQQQW','QQQQQQF','QQQQQWW','QQQFF'],
 'fifth':['TTTTTQQQQW','TTTTTTTQQQQQ','TTTTTQQQF','TTTTTQQWW','TTTQQQQQW'],
 'ladder':['TTTTQQQZZZ','TTTTTQQQZZ','TTTTTTQQQQZ','TTTTTTTQQQW','TTTTTQQZZZ'],
 'third':['T'*16],
 'fourth':['D'*10,'D'*7+'W','D'*5+'WW','D'*4+'WF','D'*6+'F'],
 'angular':['PPPPPPPPP','PPPPPPPW','PPPPPPF','PPPPPWW','PPPFF'],
 'sixth_only':['ZZZZZZZ','ZZZZZW','ZZZZF','ZZZZWW','ZZFF'],
 'uncompressed_spectrum':['RRRRRR','RRRWW','RRRRF','AAAA','AAAF'],
}
def getplans(paths):
    return [Plan(s,mu,rate) for s in paths for mu in [.003,.01,.03,.1] for rate in [.14,1/3,.6]]
def rank(r):
    # Same lexicographic selection criterion within every family.
    return (-r['hit'],r['mean_log'],r['median'],r['dual']+r['plain'],r['path'])
def test():
    folder=BASE/'data/C10/tune'
    guard=Guard(folder)
    T=read(BASE/'data/C09/tasks.json')
    specs=[devspec(i) for i in range(len(T))]
    pool=extended()
    E=[Engine(s,pool) for s in specs]; initial=[start(s) for s in specs]
    ref=np.array([r['ref']['phi'] for r in T])
    best={}
    for k,(family,paths) in enumerate(FAMILIES.items()):
        p=folder/f'{family}.json'
        if not p.exists():
            plans=getplans(paths)
            for plan in plans:assert E[0].cost(plan.path)<=366,plan.path
            t=perf_counter()
            vals,costs=scoring(E,initial,plans,366,guard)
            stats=metrics(vals,ref)
            allrows=[dict(**asdict(plan),**{s:v[j] for s,v in stats.items()},dual=costs[:,j,0].mean(),
                           plain=costs[:,j,1].mean()) for j,plan in enumerate(plans)]
            save(p,dict(variants=sorted(allrows,key=rank),seconds=perf_counter()-t))
        best[family]=b=read(p)['variants'][0]
        print(f"{family:22} {b['path']:17} {b['mu']:.3f} {b['rate']:.2f} {b['hit']:3d} {b['mean_log']:.3f} {b['median']:.3g}",flush=True)
        guard.tick(k+1,len(FAMILIES))
    save(folder/'best.json',best)
if __name__=='__main__':test()
