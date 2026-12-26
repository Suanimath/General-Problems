"""DG30. Disjoint input checks of the chord approximation and optical gradient."""
from chord_opt import *
from chord import target
from wave_dg import across
def cases():
    # No DG20/DG27 input IDs. Some may share basins.
    for i in (5,6,13,23):
        name=f'DG{i:02d}'
        rows=read(DATA/name/'candidates.json')
        keys=sorted([int(k[6:]) for k,v in rows.items() if v['free']])
        for j in np.linspace(0,len(keys)-1,9,dtype=int):
            k=int(keys[j]);v=rows[f'trial_{k}']
            yield name,k,point(v)[0]
def fd(L,z,e,rng):
    Y,_,_=e.real(z,True)
    T=e.polychromatic(Y)[0]
    M=moments(e,L.f,5,L.n,L.n,L.midpoint)
    mag,G=M.evaluate(T/M.poly_scale[:,None],True)
    t=OptBundle(L,e,7,-1.)
    y=t.work(z,True)[0]
    loss=np.maximum(0.,L.target-mag).ravel()*L.strength
    require(max(abs(y[-10:,0]-loss))<1.e-12,'integrated residual')
    require(np.max(abs(y[-10:,1:]+G.reshape(10,37)*(loss>0)[:,None]*L.strength))<1.e-9,'integrated jacobian')
    errs=[]
    for j in range(5):
        v=rng.normal(size=len(z));v[19:]*=.01
        v/=max(1.,np.max(abs(T[:,1:]@v/M.poly_scale)))
        h=1.e-6
        Q=[M.predict(z+k*h*v,e) for k in [-2,-1,1,2]]
        x=(Q[0]-8.*Q[1]+8.*Q[2]-Q[3])/(12.*h)
        errs.append(np.linalg.norm(x-G@v)/max(1.,np.linalg.norm(G@v)))
    return max(errs)
def run():
    root=DATA/'DG30';guard=Guard(root)
    out=[]
    todo=list(cases())
    opts=[(5,8,False),(5,8,True),(5,6,False),(5,12,False)]
    for j,(n,k,z) in enumerate(todo):
        dest=root/f'trial_{j}.json'
        if not dest.exists():
            L=Opt(Cap(),guard,lat=.2,beta=.07,n=6)
            L.active=True
            e=samples('5c')
            rng=np.random.default_rng([26122630,j])
            afd=fd(L,z,e,rng)
            a=across(z,[0.,9.8,14.],32,104,guard=guard)
            Y=target(a)
            x=[moments(e,CODE_F,d,m,m,b).predict(z,e)for d,m,b in opts]
            save(dest,dict(source=n,num=k,fd=afd,options=opts,true=Y,wave=a,pred=x))
            print(j,n,k,afd,round(a['rms_max_um'][0],3),np.round(np.max(abs(x-Y),axis=(1,2)),4),flush=True)
        out.append(read(dest));guard.tick(j+1,len(todo))
    print('max fd',max(r['fd'] for r in out))
    for threshold in [6.,15.,1.e4]:
        a=[r for r in out if r['wave']['rms_max_um'][0]<threshold]
        if len(a)==0:continue
        d=np.abs([np.array(r['pred'])-r['true'] for r in a])
        print(threshold,len(a),'mean',np.round(d.mean(axis=(0,2)),4),'max',np.round(d.max(axis=(0,2)),4),flush=True)
if __name__=='__main__':run()
