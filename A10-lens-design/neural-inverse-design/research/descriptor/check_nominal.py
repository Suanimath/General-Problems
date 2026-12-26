"""LD01h. Original-grid gradients and penalty branch checks."""
from nominal import *
from quality_dg import point
import numpy_dg
def check(v,auth,seed,guard):
    z,g=point(v)
    y=model(z,True,free=v['free'])
    E=edges(z,True)
    npy=numpy_dg.audit(v)
    value=y['value'];d=abs(value-auth['F'])
    err0=np.max(abs(E[:,:,0].min(axis=0)-npy['edge']))
    require(d<2.e-10*max(1.,auth['F']) and err0<5.e-9,'original score or auxiliaries')
    x=full(y)
    require(abs(x[:,0]@x[:,0]-value)<1.e-10*max(1.,value),'stacked model')
    errs=[]
    if v['free']:
        rng=np.random.default_rng([26122605,seed])
        for _ in range(3):
            u=rng.normal(size=37)*np.r_[np.full(10,.07),np.ones(9),np.ones(18)*.008]
            step=1.e-5
            qa,qb,qc,qd=[edges(z+t*step*u,False)[:,:,0]for t in [-2,-1,1,2]]
            d1=(qa-8.*qb+8.*qc-qd)/(12.*step)
            d2=E[:,:,1:]@u
            ef=np.max(abs(d1-d2))/max(1.,np.max(abs(d2)))
            a,b,c,e=[model(z+t*step*u,False)['u'][:,0]for t in [-2,-1,1,2]]
            d1=(a-8.*b+8.*c-e)/(12.*step)
            d2=y['u'][:,1:]@u
            eu=np.linalg.norm(d1-d2)/max(1.,np.linalg.norm(d2))
            errs.append((ef,eu));guard.tick(0,1)
    return dict(delta=d,edge_error=err0,fd=errs,cost=COST)
def main():
    root=DATA/'LD01h';guard=Guard(root)
    z=[]
    for key in ('LD00p','DG15','LD02a'):
        p=DATA/key
        for j,(name,x)in enumerate(read(p/'candidates.json').items()):
            auth=read(p/'author'/(name+'.json'))
            if key=='LD02a' and int(name.split('_')[1])>25:continue
            dest=root/f'{key}_{name}.json'
            if not dest.exists():
                try:record=check(x,auth,j,guard)
                except ArithmeticError as e:
                    if not auth['terms']['dropped_x10']:raise
                    record=dict(issue=str(e))
                save(dest,record)
            z.append(read(dest))
            guard.tick(0,1)
    print(len(z),sum('issue'in v for v in z),COST,
          max(t.get('delta',0.)for t in z),max(t.get('edge_error',0.)for t in z),
          np.max([q for r in z for q in r.get('fd',[])],axis=0))
if __name__=='__main__':main()

