"""Catalogue cuts, local clusters and progressive real-glass assignment.

Only admissible catalogues are intersected. Damped optical merit is a
selector. No ranking from a surrogate is promoted to a measured score.
"""
from p4_raw import *
from p4_cuts import Slice
import p4_bond as bond

class RawSlice(Slice):
    features=V
    def __init__(self,x,S,k=7,eta=18.,lam=.000025,preset='f4c',slot=11,mask=0):
        self.x=v=raw(x);self.eta=eta;self.S=S
        self.slot=slot;self.mask=mask
        F=bond.traceBond(mask,slot,k) if mask else rays(k,preset,slot)
        t=F(x,44,5)
        if t is None:raise ValueError('infeasible ray geometry')
        R,C=t
        m=bond.weld(mask)
        col,A,b=constraints(S,omit=np.r_[m+1,m+12])
        self.col=col;self.geom=len(C[0])
        self.J=pullback(R,v)[col];self.r=R[0].copy()
        self.Q=np.vstack((pullback(C,v)[col].T,A[:,col]))
        self.s=np.r_[C[0],b+A@v]
        self.H=self.J@self.J.T+np.diag(lam*qc.metric[col]**2)
        self.c=self.J@self.r
        self.mu=qp(self.H,self.c,self.Q,self.s,eta,True)[1]
    def cut(self,mu):
        u=mu@self.A
        return -(u@cho_solve(self.L,u,check_finite=False)+mu[:40]@mu[:40]/self.eta**2),-2*(mu@self.B)
    def optimize(self,t):
        a=self.i;b=self.k
        v=t[1:]
        c=self.c0+self.H1@v
        s=self.s+self.D@v
        d,mu,diag=qp(self.H0,c,self.A,s,self.eta,True)
        z=self.x.copy()
        z[self.col[b]]+=d
        z[self.I]+=v
        if min(s[40:]+self.A[40:]@d,default=0.)< -1.e-10:z=constrain(z,self.S)
        P=z[self.col]-self.x[self.col]
        r=self.r+P@self.J
        scale=self.H.diagonal()-np.einsum('ij,ij->i',self.J,self.J)

        g=s+self.A@P[b]
        val=merit(r,g[:40],self.eta)+(P*P)@scale
        cut,q=self.cut(mu)
        dualval=cut+q@t+t@self.R@t
        return val,dualval,cut,q,optical(z),diag,min(g[:40])
def candidates(x,S,keep=10,lam=.00003,k=7,version='f4c',slot=11,mask=0,select=None):
    sl=RawSlice(x,S,k,lam=lam,preset=version,slot=slot,mask=mask)
    candidates=[]
    for j,t in enumerate(S):
        if len(t)==1 or (select is not None and j not in select):continue
        sl.define([j])
        p=np.array(t)
        for i in [j-1,j+1]:
            if 0<=i<6 and mask&(1<<min(i,j)) and len(S[i])==1:
                p=p[p!=S[i][0]]
        if not len(p):return []
        top,info=sl.choose(p[:,None],keep,limit=keep*3,strict=False)
        if not top:return []
        candidates.append((np.sqrt(top[0][0]),j,top,info))
    return sorted(candidates,key=lambda t:-t[0])
def load_root(key):
    I=qc.baseline('f4c')[1]
    if ':' in key:
        name,row=key.split(':');p=np.load('models/'+name+'.npz')
        x=p['x'][int(row)]
        if 'I'in p.files:
            I=p['I']
            if I.ndim==2:I=I[int(row)]
    elif key=='f4c' or Path('models/'+key+'.json').exists():x,I,_=qc.baseline(key)
    else:
        p=load_anchor(key)
        x=seed(p,np.zeros(18),np.zeros(25))
    return x,I.copy()

def profile(key,tag,locked='12',version='f4c',mode='all'):
    x,I=load_root(key)
    fixed=tuple(int(a)-1 for a in locked if a.isdigit())
    S=scopes(I,fixed,mode=='ordinary')
    x,f,hist=refine(x,S,[(7,9.,55),(13,55.,45),(14,420.,30),(16,3700.,19)],.00005,version)
    print('base',key,f,violation(x),flush=True)
    out={};keep=list(S)
    for fm,j,best,info in candidates(x,S,64,version=version,k=13):
        U=np.array([a[1][0]for a in best])
        errors=[a[0]-a[3] for a in best]
        print('slot',j+1,info[:2],fm,desc(U[:3]),max(errors),min(errors),flush=True)

        keep[j]=tuple(U)
        out[str(j+1)]=dict(material=desc(U),metric=[math.sqrt(v[0])for v in best],
                  max_gap=float(max(errors)),min_gap=float(min(errors)),steps=int(info[1]))
    data=dict(source=key,locked=locked,mode=mode,preset=version,base=float(f),history=hist,choices=out)
    X=[x];cost=[f];sizes=[len(allids)]
    for width in (48,24,12,6,3,1):
        T=tuple(t[:width]for t in keep)
        res=refine(X[-1],T,[(7,9.,45),(13,50.,35),(14,340.,25),(16,3500.,17)],.0002,version)
        if res is None:break
        y,val,details=res
        X.append(y);cost.append(val);sizes.append(width)
        print('shrink',width,val,details[-1][5:7],flush=True)
        data[str(width)]=details
    save('runs/'+tag+'.json',data)
    np.savez('models/'+tag+'.npz',x=X,c=cost,width=sizes,I=I,nearest=[t[0]for t in keep])
if __name__=='__main__'and sys.argv[1]=='profile':profile(*sys.argv[2:])


def pathfit(y,S,src,slot,mask,profile,reg):
    m=bond.weld(mask)
    F=None if mask==0 else (lambda k:bond.traceBond(mask,slot,k))
    val=refine(y,S,profile,reg,src,slot,np.r_[m+1,m+12],F)
    if val is None:return None
    z,f,hist=val
    return bond.union(z,mask),f,hist

def successor(x,p,j,mat,S,src,slot,mask,n,calls,fast=True):
    F=list(S);F[j]=(int(mat),);F=tuple(F)
    final=all(len(t)==1 for t in F)
    v=raw(p);ox=raw(x)
    for blend in (1.,.36,0.):
        z=optical(ox+blend*(v-ox))
        z[25+3*j:28+3*j]=qc.h[mat]
        sched=([(7,7.,27),(7,24.,19)] if fast else [(7,10.,33),(13,35.,24)])
        if final:sched=[(7,6.,32),(13,40.,27)]
        a=pathfit(z,F,src,slot,mask,sched,.0002)
        if a is not None:break
    if a is None:return
    z,f,logs=a
    calls[:]+=logs[-1][-2:]
    if f>.36 or not np.isfinite(f):return
    if final and f<.21:
        sched=[(14,550.,25)]+([(16,3400.,14)]if not mask else [])
        a=pathfit(z,F,src,slot,mask,sched,1.e-5)
        if a is None:return
        z,f,hist=a
        calls[:]+=hist[-1][-2:]
    return z,f,F

def choose_one(groups,rule,depth):
    if not groups:return
    if rule=='hard':return groups[0]
    if rule=='easy':return groups[-1]
    if rule=='mix':return groups[-1 if depth%2 else 0]
    if rule=='front':return min(groups,key=lambda t:t[1])
    if rule=='ratio':
        # High marginal price, large separation of first and fourth candidates.
        return max(groups,key=lambda t:t[0]+.45*math.sqrt(t[2][min(3,len(t[2])-1)][0]))
    if rule.isdigit():
        return min(groups,key=lambda t:rule.find(str(t[1]+1))if str(t[1]+1)in rule else 10)
    raise ValueError(rule)


def progressive(key,tag,held='0',rule='hard',size='10',trial='8',src='f4c',
                mode='all',slot='11',mask='0',damping='2.5e-5'):
    beam=int(size);child=int(trial);slot=int(slot);mask=int(mask);lam=float(damping)
    begin=time.monotonic();hist=[];calls=np.zeros(2,int)
    x,I=load_root(key)
    locked=[int(v)-1 for v in held if v.isdigit()and int(v)>0]
    S=scopes(I,locked,mode=='ordinary')
    if mode=='local':
        S=tuple(t if len(t)==1 else tuple(catalogue[np.argsort(np.linalg.norm(V[catalogue]-raw(x)[25:].reshape(6,3)[j],axis=1))[:84]])for j,t in enumerate(S))
    if mode!='skip':
        x,f,log=pathfit(x,S,src,slot,mask,[(7,7.,41),(13,34.,28)],.00004)
    else:
        v=(bond.traceBond(mask,slot,13) if mask else rays(13,src,slot))(x,1,5)
        f=norm(v[0][0])
    print('root',key,rule,held,f,mode,slot,mask,flush=True)
    live=[(f,x,S,(),(float(f),),None)]
    done={}
    length=sum(len(t)>1 for t in S)
    for depth in range(length):
        new=[];seen=set()
        for _,x,S,order,history,prior in live:
            # Pick which component to make discrete. The same column is
            # *not* required at every node, as contacts can switch.
            if prior is None:
                groups=candidates(x,S,child,lam,version=src,slot=slot,mask=mask)
            else:groups=prior
            part=choose_one(groups,rule,depth)
            if part is None:continue
            v,j,u,stat=part
            for t in u[:child]:
                pred,choice,p=t[:3]
                mat=choice[0]
                sign=tuple(mat if i==j else c[0] if len(c)==1 else -1 for i,c in enumerate(S))
                if sign in seen:continue
                seen.add(sign)
                ret=successor(x,p,j,mat,S,src,slot,mask,depth,calls)
                if ret is None:continue
                y,cost,T=ret
                if depth==length-1:
                    if not (max(violation(y))<1.e-10 and np.max(abs(qc.inverse(y[25:].reshape(6,3))-G[list(sign)]))<1.e-11):
                        raise ValueError('non-catalogue endpoint')
                    done[sign]=(y,cost,order+(j,),history+(cost,),math.sqrt(pred))
                else:new.append((cost,y,T,order+(j,),history+(cost,)))

        shortlist=sorted(new,key=lambda a:a[0])[:2*beam]
        live=[]
        for cost,y,T,order,history in shortlist:
            groups=candidates(y,T,child,lam,version=src,slot=slot,mask=mask)
            if not groups:continue
            future=groups[0][0]
            priority=.45*cost+.55*future
            live.append((priority,y,T,order,history,groups))
        live.sort(key=lambda a:a[0]);live=live[:beam]
        best=min([v[1]for v in done.values()]or [1.])
        row=[depth,len(seen),len(new),len(live),len(done),min([v[0]for v in new]or[1.]),best,*calls,time.monotonic()-begin]
        hist.append(row)
        print('lock',tag,depth,len(seen),len(done),round(row[5],8),round(best,9),calls,round(row[-1],1),flush=True)
        if not live:break
    if not done:
        print('no terminal design');return
    ids=sorted(done,key=lambda q:done[q][1])
    X,F,orders,obj,P=map(np.asarray,zip(*(done[j]for j in ids)))
    np.savez('models/'+tag+'.npz',x=X,I=ids,c=F,order=orders,history=obj,estimate=P,stats=hist,slot=slot,mask=mask,
         key=key,preset=src,child=child,beam=beam,mode=mode,rule=rule)
    print('best',tag,F[0],desc(ids[0]),orders[0]+1,obj[0],flush=True)
if __name__=='__main__'and sys.argv[1]=='walk':progressive(*sys.argv[2:])

