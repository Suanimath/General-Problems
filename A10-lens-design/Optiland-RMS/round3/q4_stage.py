"""Multiple reference prescriptions, stop surfaces and contact charts."""
from q4_ball import *
from q4_tune import *
full_settings=settings+[(.003,0.),(.006,0.),(.003,.001),(.006,.002),(.001,.003),(.002,.006),(.003,.03),(.02,.002)]
def search(label,anchors='q4loc11,q4loc10',rm='.8',rz='2.5',rms='.169',reg='0',work='2000000000',order='021543',extras='0123'):
    plans=[]
    keep={}
    for tag in anchors.split(','):
        a=dict(np.load('models/'+tag+'.npz'))
        doc=read('models/'+tag+'.json')
        mode=doc['slot']
        used=[]
        for key in extras:
            extra=tuple(j for j in [(),(21,),(22,),(21,22)][int(key)]if j not in a['act'])
            if extra in used:continue
            used.append(extra)
            s=setup(a,float(reg),extra)
            if s is None:print(tag,'indefinite shape');continue
            I,p,stats=search6(a,s,tuple(map(int,order)),float(rm),float(rz),float(rms),maxwork=int(work),settings=full_settings)
            X=np.c_[(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(len(p))]
            slack=(X@s['slack'].T).min(1)
            mu=(X@s['mu'].T).min(1)
            Y=np.tile(a['x'],(len(p),1))
            Y[:,free]+=X@s['M'].T/metric[free]
            Y[:,25:]=h[I].reshape(-1,18)
            good=(slack>=-1e-7)&(mu>=-1e-7)
            score=p+np.minimum(slack,0.)**2+np.minimum(mu,0.)**2
            for k,(i,val)in enumerate(zip(I,score)):
                code=(int(mode),*i)
                if code not in keep or val<keep[code][0]:
                    keep[code]=(val,p[k],slack[k],mu[k],Y[k],len(plans))
            stats.update(rm=float(rm),rz=float(rz),rms=float(rms),extra=list(extra),reg=float(reg),
                   source=tag,hash=sha('models/'+tag+'.npz'),maxwork=int(work),settings=full_settings,
                   feasible=int(good.sum()),n_colors=len(catalogue),best_good=float(p[good].min(initial=1.)))
            plans.append(stats)
            print(tag,extra,int(sum(c[1]for c in stats['counts'])),len(I),stats['feasible'],stats['best_good'],stats['complete'],len(keep),flush=True)
            save('runs/'+label+'.json',plans)
    if not len(keep):return
    X=np.array(list(keep))
    cost,val,slack,mu,x,plan=map(np.asarray,zip(*keep.values()))
    j=cost.argsort()
    np.savez_compressed('models/'+label+'.npz',I=X[j,1:],mode=X[j,0],x=x[j],plan=plan[j],cost=cost[j],p=val[j],slack=slack[j],mu=mu[j])
@lens.lru_cache(6)
def route(mode):
    d=read('models/fixed2.json');d['slot']=int(mode)
    return (stages(d,((4,.8,35),(6,7.,38))),stages(d,((7,25.,50),(13,200.,55),(14,1200.,24))),CPU(d,14))
def polish(label,source,cap='1000',top='70',attempt='21'):
    data=dict(np.load('models/'+source+'.npz'))
    n=min(len(data['I']),int(cap))
    docs=read('runs/'+source+'.json')
    anchors=[np.load('models/'+doc['source']+'.npz')['x']for doc in docs]
    X=data['x'][:n].copy()
    c=np.full(n,np.inf)
    for j in range(n):
        early,_,F=route(data['mode'][j])
        anchor=anchors[data['plan'][j]]
        x=data['x'][j].copy()
        for k in attempt:
            x[:25]=anchor[:25]+(.5*int(k))*(data['x'][j,:25]-anchor[:25])
            v,r=chain(x,early)
            if r[-1]<c[j]:X[j],c[j]=v,r[-1]
        if (j+1)%100==0:print(j+1,c[:j+1].min(),flush=True)
    rank=c.argsort()[:int(top)]
    final=[];vals=[];slack=[]
    for j in rank:
        _,late,F=route(data['mode'][j])
        x,r=chain(X[j],late)
        final.append(x)
        v=F(x,1,5)
        if v is None:vals.append(np.inf);slack.append(-np.inf);continue
        vals.append(np.linalg.norm(v[0][0]));slack.append(v[1][0].min())
    for k in np.argsort(vals)[:4]:
        j=rank[k]
        print(j,data['mode'][j],desc(data['I'][j]),vals[k],slack[k],data['p'][j])
    np.savez_compressed('models/'+label+'.npz',I=data['I'][:n],mode=data['mode'][:n],x=X,c=c,pick=rank,final=final,r=vals,g=slack)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
