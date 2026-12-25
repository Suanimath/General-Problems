"""J03 development. Continuous index is a proposal, never a valid submission."""
from local import *
def materials():
    t=catalog()
    return {k:v for k,v in t.items() if v['n'][1]>1.4 and ('ohara' in v['source'] or 'schott' in v['source'])}
def nearest(x,b):
    g=[min(b,key=lambda k:abs(b[k]['n'][1]-u)) for u in x[19:]]
    return g,indices(g,b)[1]
def round_dev():
    root=DATA/'J03';guard=Guard(root)
    b=materials();seeds=read(root/'seeds.json')
    lo=min(o['n'][1] for o in b.values());hi=max(o['n'][1] for o in b.values())
    print('valid materials',len(b),lo,hi,flush=True)
    for j,(i,niter) in enumerate([(5,0),(3,0),(5,260),(3,260),(7,260),(1,260)]):
        path=root/f'nearest_{i}_{niter}.json'
        if path.exists():continue
        x=np.array(seeds[i]['x'])
        pre=None
        if niter:
            pre=solve(x,variable=True,maxcall=niter,index_bounds=(lo,hi),guard=guard)
            x=pre['x']
        g,n=nearest(x,b)
        print('dev',i,niter,'relax',evaluate(x,jac=False)[2]['J'],'glass',g,flush=True)
        methods={}
        for tag,v in (('plain',np.r_[x[:19],n]),('transport',transport(x,n,True))):
            s=solve(v,maxcall=150,guard=guard)
            s['start']=v
            methods[tag]=s
            print(tag,s.get('J'),s.get('rms_um'),s.get('min_forward'),s.get('issue'),flush=True)
        save(path,dict(i=i,niter=niter,prep=pre,relaxed=x,glasses=g,methods=methods))
        guard.tick(j+1,6)
if __name__=='__main__':round_dev()
