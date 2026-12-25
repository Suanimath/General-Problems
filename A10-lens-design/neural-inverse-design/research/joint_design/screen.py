"""J10 exploratory screening. Full nonlinear reoptimization of shortlisted moves."""
from joint_search import *

def basic(z,g):
    m=model()
    y=new_state(z,m.index[m.id(g)])
    return dict(glasses=g,anchor=y,warm=y)
def run():
    root=DATA/'J10';guard=Guard(root)
    # Diagnostic only, on already known J07 states.
    cases=[(j,which) for which in ['relax','rounded'] for j in (3,0,2,1)]
    runs=[('anchored','warm'),('linear','warm'),('cubic','warm'),('anchored','anchor')]
    for k,(j,which) in enumerate(cases):
        ref=read(DATA/f'J07/trial_{j}.json')
        z=np.array(ref[which]['z']);state=z
        for method,init in runs:
            f=root/f'{which}_{j}_{method}_{init}.json'
            if f.exists():continue
            items,meta=search(z,width=12,mode=method,best=20)
            a=items[0]
            res=polychromatic(a[init],maxcall=180,guard=guard)
            g=a['glasses']
            comparable=ref['rounded'] if which=='relax' else None
            info=dict(candidate=a,search=meta,source=j,base=which,mode=method,initial=init,fit=res)
            save(f,info)
            print(which,j,method,init,'p/r',round(a['pred'],6),round(meta['cpu'],4),g,flush=True)
            brief('out',res)
            guard.tick(k,len(cases))
        if which=='rounded':
            f=root/f'{which}_{j}_stay.json'
            if not f.exists():
                res=polychromatic(z,maxcall=181,guard=guard)
                save(f,dict(source=j,base=which,mode='stay',fit=res,candidate=dict(glasses=ref['glasses'])))
                brief('stay',res)
        guard.tick(k+1,len(cases))
if __name__=='__main__':run()

