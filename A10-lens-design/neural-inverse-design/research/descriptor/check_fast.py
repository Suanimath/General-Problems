"""DG26. Differential tests and timed paired re-solves with identical inputs."""
from preflight import *
from fast_dg import Bundle
def check(L,z,e):
    cap=Probe(e);sign=1. if z[7]>=0. else -1.
    v=Bundle(L,e,7,sign)
    try:Y,C,_=e.real(z,True,cap)
    except ArithmeticError:
        try:v.work(z,True)
        except ArithmeticError:return dict(event='ray')
        raise
    H,G=constraints(z,C,True,L,7,sign,Y[0])
    y=view(Y,e,L.beta,L)
    p=pencil(np.stack(cap.values).reshape(3,len(e.small),2,-1),L.beta)
    y1,h1,g1,p1=v.work(z,True,True)
    y2,h2,_,p2=v.work(z,False,True)
    r,w=probe(z,e,L,7,sign)
    r1,w1=v.probe(z)
    errors=[np.max(abs(a-b))for a,b in ((y,y1),(H,h1),(G,g1),(p,p1),(y[:,0],y2[:,0]),
                                        (H,h2),(p[:,0],p2[:,0]),(r,r1),(w,w1))]
    require(max(errors)<1.e-9,'compiled and reference paths disagree '+str(errors))
    return dict(error=errors)
def audit(root,guard):
    results=[]
    src=[('DG06',35),('DG20',69),('DG23',119),('DG13',12),('DG14',6),('DG14',34)]
    for j in range(48):
        if j<24:
            exp,i=src[j%len(src)]
            x=read(DATA/exp/f'trial_{i}.json')
            z=np.array(x['full_grid']['z'] if j<12 or x.get('relaxed') is None else x['relaxed'])
        else:z=generate_gauss(26122623,j-24,pool=45 if j<36 else 107)['z']
        L=Image(Cap(),guard,beta=.07 if j%4 else 0.,lat=[.2,0.,1.][j%3],
                shop=[MILD,None,FULL,SHOP][j%4],cylinder=j%5!=3)
        for e in [samples(n,9 if n=='7b' else 5) for n in ['4a','5c','6b','7b']]:
            t=check(L,z,e);results.append(t)
        guard.tick(j+1,48)
    print('events',sum('event' in x for x in results),'max',np.max([x['error'] for x in results if 'error' in x]))
    save(root/'differential.json',results)
def optimize(z,L):
    a=initialize(L,z,steps=68,which='5c',unlock=(1,2,3,4,5,6,8,9))
    L.beta=.07;L.lat=.6
    race(L,a,batch=5,firstn=26,after=5,hold=2)
    return L.finish()
def timed(root,guard):
    kinds=[None,Bundle]
    # Cache the fixed rule, glass table and compiled library before both measurements.
    for k in kinds:
        L=Image(Cap(),guard,beta=.02,lat=0.)
        L.engine=k
        optimize(templ((1,-1),True)[0],L)
    for j in range(12):
        x=generate(26122626,j,mode='nominal' if j<6 else 'stress')
        for i in (j%2,1-j%2):
            p=root/f'trial_{2*j+i}.json'
            if p.exists():continue
            L=Image(Cap(53000,34000,3.),guard,beta=.02,lat=0.,shop=[None,FULL,MILD][j%3])
            L.engine=kinds[i]
            t=optimize(x['z'],L)
            t.update(start=x['z'],draw=x,compiled=bool(i))
            save(p,t);show((j,i),t)
            guard.tick(0,1)
    export(root);guard.tick(24,24,True)
if __name__=='__main__':
    root=DATA/'DG26';guard=Guard(root)
    audit(root,guard);timed(root,guard)
