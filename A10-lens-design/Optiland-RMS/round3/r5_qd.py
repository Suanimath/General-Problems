"""Real-catalogue quality-diversity search at the competition stop.
Every centre is a real six-tuple. Fractional proposals never earn scores.
"""
import numpy as np
from scipy.spatial import cKDTree
from r5_signal import feature,Meter,cost,qc
from r5_mega import Emitter,Archive
from q4_tune import dual,tune,merit
from collections import Counter
from pathlib import Path
from time import process_time, monotonic
import hashlib,sys,json
from dataclasses import dataclass
gidx=qc.geoid
pattern=np.tile([.13,.074,.070],6)
metric=qc.metric[gidx]
def geometric(R,S,w,reg):
    """Schur transport with a common detector and common field centroids."""
    a=R[1+gidx];b=S[1+gidx]
    v=R[26:]*pattern[:,None];t=S[26:]*pattern[:,None]
    h=a@a.T+np.diag(reg*metric**2)
    D=np.vstack((R[0],v))
    L=np.linalg.solve(h,np.column_stack([-a@D.T,b]))
    free=L[:,:19];p=L[:,19:]
    g=np.vstack((S[0],t))+free.T@b
    Q=b.T@p;Q=np.ascontiguousarray((Q+Q.T)*.5)
    price=1./(w*w)
    def move(change):
        pre=change@free.T
        risk=np.ascontiguousarray(change@g)
        U=np.array([dual(Q,u,price) for u in risk])
        return pre+U@p.T
    # Candidate generation is smooth on the central contact branch.
    # Each real proposal then resolves its own inequalities.
    ix=np.flatnonzero(S[0]<1.e-4)
    transport=free.copy()
    if len(ix):
        F=Q[np.ix_(ix,ix)]+np.eye(len(ix))*price
        transport-=p[:,ix]@np.linalg.solve(F,g[:,ix].T)
    y=D+transport.T@a
    slack=np.vstack([S[0],t])+transport.T@b
    y=np.column_stack([y,w*slack[:,ix],np.sqrt(reg)*transport.T*metric])
    return move,transport,y
def chart(Y,S,p,w,reg,dirs):
    move,A,y=geometric(Y,S,w,reg)
    cost_grad=y[1:]@y[0]
    M=p[26:][:,dirs]*pattern[:,None]+A[:,1:].T@p[1+gidx][:,dirs]
    grad=np.column_stack((cost_grad,M)).T
    return move,grad,y
def proposal_merit(F,x,w,it=5):
    v=F(x,1,it)
    if v is None:return None
    y,s=v
    return np.array([np.sqrt(merit(y[0],s[0],w)),np.linalg.norm(y[0]),np.min(s[0])])
def sig():
    files='r5_qd.py r5_mega.py r5_signal.py r5_tally.py runs/r5_fee.sha256 q4_cpu.py q4_core.py q4_tune.py glass.json runs/q4_catalog.json excluded.json'.split()
    return {k:qc.sha(k)for k in files}
@dataclass
class Context:
    key:str
    seed:int
    arm:str
    def __post_init__(self):
        self.begin=process_time()
        self.rng=np.random.default_rng(self.seed)
        self.x,self.I,self.d=qc.baseline(self.key)
        assert self.d['slot']==11 and not self.d.get('cement')
        self.d=qc.read('models/f4n1.json')
        self.U=qc.catalogue
        self.scale=pattern[:3]
        self.glasses=qc.h/self.scale
        self.Tree=cKDTree(self.glasses[self.U],compact_nodes=True)
        self.I=self.U[self.Tree.query(self.glasses[self.I])[1]]
        assert np.max(abs(self.x[25:]-qc.h[self.I].ravel()))<2e-9
        self.initial=self.I.copy()
        self.fr=Meter(self.d,5)
        self.mid=Meter(self.d,7)
        self.exact=Meter(self.d,13)
        self.test=Meter(self.d,14)
        self.ledger=Counter()
        self.candidates={}
        self.used={tuple(self.I)}
        self.stale=0;self.dry=0
        self.allbest=2.e3;self.best=None
        self.HL=self.arm in ('seidel','single')
        self.optics=self.arm in ('system','coupled')
        self.special=self.arm=='coupled'
        if self.HL:
            self.D=[1,2];lo=[-.008,-.012];hi=[.008,.012];bins=[2048,2048]
        elif self.arm=='colour':
            self.D=[8,9];lo=[-96,-96];hi=[96,96];bins=[512,512]
        elif self.optics:
            self.D=[1,2,8,9,3,4,5,6]
            lo=[-.008,-.012,-96,-96,-.30,-.30,.10,-.10]
            hi=[.008,.012,96,96,.30,.30,2.50,2.]
            bins=[32,48,96,96,96,96,80,80]
        else:raise ValueError(self.arm)
        if self.arm=='single':bins=[1]*2
        self.archive=Archive(lo,hi,bins)
        self.opt=Emitter(1+len(self.D),24)
        self.center=self.x.copy();self.cenID=self.I.copy()
        self.turn=0;self.sched=[]
        self.w=6.;self.reg=.00035
    def choose(self,delta,model):
        rng=self.rng
        n=len(delta);base=self.glasses[self.cenID]
        # Alternate local, neighbouring and long proposals. Coefficients
        # select direction and length within each shell.
        r=np.array([.38,1.10,2.25])[(np.arange(n)+self.turn)%3]
        step=delta*(r/np.maximum(1.,np.linalg.norm(delta,axis=1)/2.))[:,None]
        target=base+step.reshape(-1,6,3)
        bank=self.U[self.Tree.query(target,k=11)[1]]
        I=bank[:,:,0].copy()
        if self.special:
            Q=model@model.T
            rows=np.column_stack([np.ones(n),(self.glasses[I]-base).reshape(-1,18)])
            # Gauss-Seidel on the *coupled* 18-D Schur-response
            # distance, not a separate comparison at each glass.
            for k in rng.permutation(6):
                sel=slice(1+3*k,4+3*k)
                extra=np.broadcast_to(self.cenID[k],(n,1))
                choices=np.column_stack([bank[:,k],extra])
                vals=self.glasses[choices]
                dx=vals-self.glasses[I[:,k],:][:,None]
                z=np.einsum('ntk,nk->nt',dx,rows@Q[:,sel])*2
                z+=np.einsum('ntk,ntk->nt',dx@Q[sel,sel],dx)
                z+=.003*np.sum((vals-target[:,k,None,:])**2,axis=-1)
                best=z.argmin(1)
                I[:,k]=choices[np.arange(n),best]
                rows[:,sel]=self.glasses[I[:,k]]-base[k]
        # Bounded novelty retries are counted. Never invent a label
        # for an index between two catalogued materials.
        for j in range(n):
            for it in range(13):
                key=tuple(I[j])
                if key not in self.used:break
                self.ledger['snap_retries']+=1
                k=rng.integers(6)
                I[j,k]=bank[j,k,rng.integers(1,11)]
            self.used.add(tuple(I[j]))
        return I
    def restart(self):
        self.ledger['restarts']+=1
        self.stale=self.dry=0
        self.opt.reset()
        if self.archive.data and self.ledger['restarts']%3:
            # Archive restart restricted to designs that can be brought
            # within the optical box by the same corrector.
            entries=self.archive.top(90)
            ix=self.rng.integers(max(1,min(len(entries),32)))
            z,Y=entries[ix]
            if Y[0]<.5:
                self.center=z[:43].copy();self.cenID=z[43:].astype(np.int64)
                return
        self.center=self.x.copy();self.cenID=self.I.copy()
    def batch(self,deadline=float('inf')):
        self.turn+=1
        q=feature(self.fr,self.center,44,5,not self.HL)
        if q is None:
            self.ledger['failed_centre']+=1;self.restart();return
        Y,S,p=q
        try:
            move,g,model=chart(Y,S,p,self.w,self.reg,self.D)
            delta=self.opt.sample(g,self.rng)
            I=self.choose(delta,model)
            changes=(self.glasses[I]-self.glasses[self.cenID]).reshape(-1,18)
            shift=move(np.column_stack([np.ones(len(I)),changes]))
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            self.ledger['failed_linear_solve']+=1;self.restart();return
        travel=np.linalg.norm(shift*metric,axis=1)
        X=np.tile(self.center,(len(I),1));X[:,25:]=qc.h[I].reshape(-1,18)
        X[:,gidx]+=shift*np.minimum(1,2.2/np.maximum(travel,1.e-15))[:,None]
        out=np.zeros((len(X),3+len(self.D)));out[:,0]=1e9
        self.ledger['generated']+=len(I)
        for u,x in enumerate(X):
            if process_time()>=deadline:
                self.ledger['time_discard']+=len(I)-u
                break
            self.ledger['attempted']+=1
            if np.array_equal(I[u],self.initial):
                self.ledger['anchor_duplicates']+=1
                continue
            try:
                a,v=tune(x,self.fr,2.,2,.0007,4)
                data=feature(self.fr,a,1,5,not self.HL)
                if data is None:
                    self.ledger['invalid_ray']+=1;continue
                R,B,P=data
                s=np.sqrt(merit(R[0],B[0],self.w))
                if not np.isfinite(s)or s>1e6:
                    self.ledger['unstable']+=1;continue
                X[u]=a
                out[u]=np.r_[s,np.linalg.norm(R[0]),min(B[0]),P[0,self.D]]
                self.ledger['valid_ray']+=1
                self.ledger['proxy_feasible']+=int(out[u,2]>=0)
                key=tuple(I[u])
                if key not in self.candidates or self.candidates[key][1][0]>s:
                    self.candidates[key]=(a.copy(),out[u].copy(),I[u].copy())
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                self.ledger['failed_correction']+=1
        order,n=self.archive.insert(np.column_stack([X,I]),out,out[:,3:])
        picked,w=self.opt.select(order)
        # A medoid approximation to recombination in catalogue space.
        valid=out[picked,0]<.55
        if not valid.any():self.restart();return
        k=picked[valid];wt=w[valid]/sum(w[valid])
        goal=wt@changes[k]
        d2=np.sum((changes[k]-goal)**2,axis=1)
        j=k[np.argmin(d2+5*(out[k,0]-np.min(out[k,0])))]
        self.center=X[j].copy();self.cenID=I[j].copy()
        self.dry=self.dry+1 if n==0 else 0
        if np.min(out[:,0])<self.allbest:
            self.allbest=float(np.min(out[:,0]));self.stale=0
        else:self.stale+=1
        if self.dry>=3 or self.stale>=30:self.restart()
    def milestone(self):
        return dict(cost=cost(),cpu=process_time()-self.begin,archive=len(self.archive.data),
                    candidates=len(self.candidates),best=self.allbest)
    def shortlist(self,limit):
        pool=sorted(self.candidates.values(),key=lambda c:c[1][0])
        if self.arm=='single':return pool[:limit]
        cells=self.archive.top(4*limit)
        if not cells:return pool[:limit]
        # Half from unrestricted fitness, half from elite behaviour bins
        bank=[self.candidates[tuple(z[43:].astype(np.int64))]for z,_ in cells]
        seen=set();rows=[]
        for a,b in zip(pool,bank+[None]*len(pool)):
            for v in (a,b):
                if v is None or tuple(v[2])in seen:continue
                rows.append(v);seen.add(tuple(v[2]))
                if len(rows)>=limit:return rows
        return rows
    def polish(self,source,steps,F,w,deadline,final=False):
        result=[];stat=Counter()
        for x,prev,i in source:
            if process_time()>=deadline:break
            stat['attempted']+=1
            try:
                for oracle,weight,count,damp in steps:
                    x,val=tune(x,oracle,weight,count,damp,5)
                    if val>1e8:break
                data=feature(F,x,1,6,True)
                if data is None:
                    stat['invalid']+=1;continue
                R,B,p=data;spot=float(np.linalg.norm(R[0]))
                s=float(np.sqrt(merit(R[0],B[0],w)))
                row=np.r_[s,spot,np.min(B[0]),p[0]]
                if process_time()>deadline:
                    stat['overrun_ignored']+=1;break
                if np.isfinite(s) and s<1.e5:
                    result.append((x.copy(),row,i.copy()))
                    stat['usable']+=1;stat['proxy_feasible']+=int(row[2]>=0)
                    stat['close_1e_5']+=int(row[2]>=-1e-5)
                else:stat['unstable']+=1
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                stat['failed_correction']+=1
        result.sort(key=lambda t:t[1][0])
        if result:stat['best_um']=float(result[0][1][0])
        stat['total_source']=len(source)
        return result,dict(stat)
    def run(self,seconds):
        t=self.begin
        # No scores admitted from an iteration crossing the final limit.
        while process_time()<t+.42*seconds:
            self.batch(t+.42*seconds)
        a=self.milestone()
        short=self.shortlist(int(64+seconds*16))
        best,stage=self.polish(short,[(self.mid,8.,34,.00017)],self.mid,10.,t+.75*seconds)
        b=self.milestone()
        finish,grade=self.polish(best,[(self.exact,85.,35,.000020),(self.test,800.,29,.000004)],
                           self.test,800.,t+seconds,True)
        c=self.milestone()
        doc=dict(arm=self.arm,seed=self.seed,key=self.key,budget_seconds=seconds,
          steps=self.turn,events=dict(self.ledger),inside=len(self.archive.data),outside=self.archive.edge,
          unique=len(self.candidates),generation=a,selection=b,total=c,local=stage,dense=grade)
        def pack(rows):
            return np.array([np.r_[x,i,y] for x,y,i in rows])
        return doc,dict(top=pack(finish),starts=pack(short[:40]),middle=pack(best[:40]))
def run(tag,seconds="9",keys="f4n1",seeds="791",arms="single,seidel,colour,system,coupled"):
    assert tag.startswith('r5_')
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    docs=[];out=[];hashes=sig();seconds=float(seconds)
    for i,key in enumerate(keys.split(',')):
        for j,seed in enumerate(map(int,seeds.split(','))):
            allarms=arms.split(',')
            rng=np.random.default_rng(577+seed+17*i)
            for arm in rng.permutation(allarms).tolist():
                code=json.dumps([key,seed,arm,seconds,hashes],sort_keys=True)
                path=folder/f'{key}_{seed}_{arm}.npz'
                if not path.exists():
                    w0=monotonic();t0=process_time();cost(True)
                    trial=Context(key,seed,arm);trial.begin=t0
                    doc,data=trial.run(seconds)
                    doc.update(wall=monotonic()-w0,cpu=process_time()-t0)
                    tmp=path.with_suffix('.temp.npz')
                    np.savez_compressed(tmp,code=code,doc=json.dumps(doc),**data);tmp.replace(path)
                    print(key,seed,arm,'d',doc['steps'],doc['unique'],'coarse',doc['local'].get('best_um'),
                        'fine',doc['dense'].get('best_um'),'budget',doc['cpu'],doc['wall'],flush=True)
                q=np.load(path)
                assert str(q['code'])==code
                d=json.loads(str(q['doc']));docs.append(d)
                for r in q['top'][:4]:out.append((r[49],key,seed,arm,r))
    qc.save('runs/'+tag+'.json',dict(hashes=hashes,tests=docs))
    if out:
        out.sort(key=lambda t:t[0])
        data=np.array([a[-1]for a in out])
        np.savez_compressed('models/'+tag+'.npz',x=data[:,:43],I=data[:,43:49].astype(np.int64),cost=data[:,49:],
            key=[a[1]for a in out],seed=[a[2]for a in out],arm=[a[3]for a in out])
        print('best',tag,len(data),data[0,49:52],qc.desc(data[0,43:49].astype(np.int64)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

