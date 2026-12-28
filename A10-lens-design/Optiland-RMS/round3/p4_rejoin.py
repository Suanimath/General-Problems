"""Rescan local high-order material combinations about a continuous optical
anchor. Index interpolation is used only for derivatives and continuation."""
from p4_join import *
from p4_anchor import load_anchor
from p4_switch import Switch
from p4_path import hop,CPU,tune,measure,coord,pack,unpack_fixed
from p4_joint import S

def spectrum(p):
    return p['x'][26:].reshape(6,3)
def combos(p,anchor_width=4):
    changed=set(np.flatnonzero(p['I0']!=p['I1']))
    return [s for s in itertools.combinations(range(6),anchor_width)if changed.issubset(s)]
def join(p,regularizers=(0.,3.e-6),width=580,upper=.000011):
    ids=catalogue;raw=spectrum(p)
    d=G[catalogue][None,:,:]-raw[:,None,:]
    rows=[]
    for shift in regularizers:
        Z,L,R=fixed(p,shift)
        pairs=sorted([blocks(seq,R)for seq in combos(p)],key=lambda v:v[1])
        last=None;info=None
        for A,B in pairs:
            if B!=last:
                info=None;gc.collect()
                info=rightside(B,R,d,len(ids));last=B
            hits=guess(A,B,info,d,R,p['r'],len(ids),upper,width=width)
            if hits is None:continue
            K,score,nsearch,neg=hits
            I=np.tile(p['I0'],(len(K),1))
            I[:,A+B]=ids[K]
            rows.append(I)
            print('rejoin',shift,A+B,nsearch,'below virtual',neg,'low',score[0]+p['f'],flush=True)
        del info
    if not rows:return np.empty((0,6),int)
    I=np.unique(np.vstack(rows),axis=0)
    return I[np.any(I!=p['I0'],axis=1)]

def warm(p,I,dz):
    z=np.array(p['cfg']['z'])
    z[1:23]+=dz[:22]*S[:22];z[24]+=dz[22]*S[22]
    return pack(z,G[I])

class Retrace:
    def __init__(self,p):
        self.p=p;cfg=p['cfg']
        self.mid=CPU(cfg,7);self.high=CPU(cfg,13);self.big=CPU(cfg,14)
        self.X=pack(np.array(cfg['z']),spectrum(p))
    def one(self,ids,dz,parts):
        if parts==1:
            x=warm(self.p,ids,dz)
        else:
            x=self.X.copy();n=spectrum(self.p)
            for j in range(parts):
                t=(j+1)/parts
                y=hop(x,coord(n+t*(G[ids]-n)).ravel(),self.mid,18.)
                if y is None:return None
                x,val=tune(y,self.mid,w=25.,steps=26,it=4)
                if val>.45:return None
        for fn,w,steps in ((self.mid,15.,35),(self.high,90.,28),(self.big,420.,19)):
            x,val=tune(x,fn,w=w,steps=steps,it=4)
            if val>.29:return None
        assert np.max(abs(x[25:]-coord(G[ids]).ravel()))<1.e-9
        rms,s=measure(unpack_fixed(x,ids),ids,self.p['cfg'],14)
        return rms,s,x


def evaluate(p,I,out,count,alternate=6):
    if len(I)==0:
        print('empty',out)
        return
    ev=Switch(p)
    rec=[ev.compute(v)for v in (G[I]-spectrum(p)).reshape(-1,18)]
    a,dz=map(np.stack,zip(*rec))
    ok=np.flatnonzero(np.isfinite(a[:,1]))
    if not len(ok):return
    req=[];g=(I!=p['I0'])@(2**np.arange(6))
    for penalty,width in [(0.,count),(1.e-6,count),(.00001,count//2)]:
        approach=a[:,1]+penalty*a[:,3]**2
        order=ok[np.argsort(approach[ok])]
        req.extend(order[:width])
        for pattern in np.unique(g):
            b=order[g[order]==pattern]
            if len(b):req.extend(b[:max(1,width//15)])
    take=np.array(list(dict.fromkeys(req)),dtype=int)
    print('pool',len(I),len(ok),len(take),'best eligible prediction',float(p['f']+a[ok,1].min()),flush=True)
    task=Retrace(p)
    states=np.full((len(take),2,43),np.nan)
    stats=np.full((len(take),2,2),np.nan)
    best=1.e3
    for j,k in enumerate(take):
        ids=I[k]
        for arm,b in enumerate((1,alternate)):
            value=task.one(ids,dz[k],b)
            if value is None:continue
            rms,s,x=value
            if rms<best:
                print('endpoint',out,j,k,b,rms,s,desc(ids),flush=True);best=rms
            states[j,arm]=x;stats[j,arm]=rms,s
    np.savez('models/'+out+'.npz',ids=I[take],stats=stats,x=states,ih=a[take],total=len(I),
             solved=len(ok),mu=p['mu'],virtual=p['x'],baseline=p['I0'],target=p['I1'],parts=alternate)
    print('tested',out,'count',len(take),'complete',np.isfinite(stats[:,:,0]).sum(),'best',best,flush=True)
def scan(names,prefix='p4rej',count='16'):
    t0=time.monotonic()
    for key in names.split(','):
        p=load_anchor(key)
        ids=join(p)
        if len(ids):evaluate(p,ids,prefix+key,int(count))
        print('done',key,'seconds',time.monotonic()-t0,flush=True)
if __name__=='__main__':scan(*sys.argv[1:])

