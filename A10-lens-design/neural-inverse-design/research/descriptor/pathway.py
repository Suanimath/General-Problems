"""DG27. Constraint continuation before catalog projection. The only accepted
merit is at the final condition set, and every intermediate optical step is charged.
"""
from preflight import *
from fast_dg import Bundle
OPEN=(1,2,3,4,5,6,8,9)
EASY=(1.6,.65,.0148)
MIDDLE=(1.6,.65,.0123)
def phase(L,z,*,initial=None,steps=68,lsteps=24,start_weight=.02,start_lat=0.,
          alpha=0.,unlock=OPEN,which='5c',scale=.5,do_restore=True):
    if do_restore:
        z=restore(L,z)
        if z is None:return None,None,None
    beta,lat,shop=L.beta,L.lat,L.shop
    L.beta=start_weight;L.lat=start_lat;L.shop=initial
    try:
        a=initialize(L,z,steps=steps,unlock=unlock,which=which,scale=scale)
        if a is None:return None,None,z
        L.shop=shop
        v=a
        if lsteps:
            if alpha:
                v=lift_local(L,a,alpha*1.e-6,steps=lsteps,which=which,mu=.0015,scale=scale)
            else:
                t=run_local(L,a,lsteps,which,relaxed=True,mu=.0016,tag='transition',material_scale=scale)
                if t and 'z' in t:v=t['z']
        return a,v,z
    finally:
        L.beta,L.lat,L.shop=beta,lat,shop
def solver(z,f,guard,cap=Cap(59000,39000,2.),beta=.07,lat=.6,shop=FULL,config=None,
           method='race',batch=5,hold=2,firstn=26,steps=20,after=7,which='5c',engine=Bundle,
           weights=WEIGHTS,screen='4a',discount=.00035,limit=0.,near_init=False,action=None):
    L=Image(cap,guard,f=f,beta=beta,lat=lat,shop=shop)
    L.engine=engine
    a,v,start=phase(L,z,**(config or {}))
    if v is not None:
        if action is not None:action(L,v)
        elif method in ['race','single_race','free_race']:
            mode=dict(race='elastic',single_race='single',free_race='free')[method]
            race(L,v,strategy=mode,batch=batch,steps=steps,after=after,which=which,hold=hold,firstn=firstn,
                 weights=weights,screen=screen,discount=discount,limit=limit)
        else:
            common_project(L,v,method,n=firstn,steps=steps,which=which,rounds=after+1,reset=True,
                           weights=weights,near_init=near_init)
    t=L.finish()
    t.update(method=method,start=z,recovered=start,relaxed=a,lifted=v,config=config,batch=batch)
    return t
def pilot():
    root=DATA/'DG27';guard=Guard(root)
    cases=list(product([SHOP,MIDDLE,EASY,FULL],[(.025,.12),(.07,.45),(.09,1.1)],range(6)))
    for i,(shop,(beta,lat),k) in enumerate(cases):
        cfg=[dict(initial=shop,steps=82,lsteps=0),dict(initial=None,lsteps=0),
             dict(initial=None,lsteps=26),dict(initial=FULL,lsteps=26),
             dict(initial=None,lsteps=26,alpha=.08),
             dict(initial=FULL,lsteps=26,alpha=.08)][k]
        z,_=templ((1,-1),True)
        p=root/f'trial_{i}.json'
        if p.exists():continue
        t=solver(z,CODE_F,guard,beta=beta,lat=lat,shop=shop,config=cfg)
        save(p,t);show((i,k),t);guard.tick(i+1,len(cases))
    export(root)
if __name__=='__main__':pilot()
