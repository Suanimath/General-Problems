"""DG08. Numerical D4 cubature for the original digital pupil only."""
from kernel import *
from scipy.special import eval_jacobi,eval_chebyt,eval_chebyu
from scipy.optimize import least_squares

@lru_cache(20)
def basis(k):
    j,i=np.array([(j,i) for j in range(k//2+1) for i in range(k-2*j+1)]).T[:,:,None]
    return j,i
def design(t,c,k):
    j,i=basis(k)
    e=2*j;u=t**e
    P=eval_jacobi(i,0,2*e,2*t-1)
    H=eval_chebyt(j,c)
    Q=(i+2*e+1)*eval_jacobi(np.maximum(i-1,0),1,2*e+1,2*t-1)*(i>0)
    return (P*u*H,(Q*u+P*e*t**np.maximum(e-1,0))*H,P*u*j*eval_chebyu(np.maximum(j-1,0),c))
@lru_cache(12)
def target(k):
    x,y=lattice().T/15.
    t=x*x+y*y
    c=1.-8.*x*x*y*y/np.maximum(t*t,1.e-100)
    return design(t,c,k)[0].mean(axis=1)
def options(k):
    n=len(target(k));out=[]
    for g in range(1,(n+3)//3+1):
        for o,b in product([0,1],repeat=2):
            n2=n-o+b-3*g
            if n2<0 or n2%2:continue
            for a in range(1,n2//2):
                for edge in (['none'] if not b else ['axis','diag','generic']):
                    out.append((o,a,n2//2-a,g,edge))
    return sorted(out,key=lambda a:(3*a[1]+2*a[2]+4*a[3]+a[0],a))
def expand(row):
    p=[];u=[]
    for t,c,w in zip(row['t'],row['c'],row['w']):
        a=np.arccos(c)*.25
        x,y=np.sqrt(t)*np.array([np.cos(a),np.sin(a)])
        if c==-1.:x=y=np.sqrt(.5*t)
        pts=sorted(set((i*g,j*h) for g,h in ((x,y),(y,x)) for i,j in product([-1.,1.],repeat=2)))
        p.extend(pts);u.extend([w/len(pts)]*len(pts))
    return np.asarray(p),np.asarray(u)

def attempt(k,opts,rng,guard,log):
    O,A,D,G,edge=opts
    n=O+A+D+G;free=np.arange(O,n)
    ideal=target(k)
    pos={'axis':O,'diag':O+A,'generic':O+A+D}.get(edge,None)
    if pos is not None:free=free[free!=pos]
    t=np.ones(n);t[:O]=0.
    c=np.r_[np.ones(O+A),-np.ones(D),np.zeros(G)]
    def calc(x):
        t[free]=x[n:n+len(free)];c[-G:]=x[-G:]
        w=x[:n]
        V,T,C=design(t,c,k)
        return V@w-ideal,np.concatenate([V,(T*w)[:,free],(C*w)[:,-G:]],axis=1)
    for trial in range(log['tries']):
        if trial%4==0:guard.tick(0,1)
        u=(np.arange(n-O)+rng.uniform(.05,.95,n-O))/(n-O)
        u=.5*(1.-np.cos(u*np.pi))
        if pos is not None:u=u[:-1]
        t[free]=rng.permutation(u)
        w=(1.-.4*abs(2*t-1.));w[:O]=.32
        c[-G:]=rng.uniform(-.42,.42,G)
        a=np.r_[w/w.sum(),t[free],c[-G:]]
        out=least_squares(lambda x:calc(x)[0],a,jac=lambda x:calc(x)[1],
                 method='lm',max_nfev=45,xtol=1.e-13,ftol=1.e-13,gtol=1.e-13)
        v,_=calc(out.x);w=out.x[:n]
        log['attempts']+=1;log['f_eval']+=out.nfev
        if max(abs(v))<2.e-12 and min(w)>.00001 and max(t)<=1. and min(t[O:])>.0001 and max(abs(c[-G:]))<.999999:
            row=dict(k=k,type=opts,t=t.copy(),c=c.copy(),w=w.copy(),error=max(abs(v)))
            p,u=expand(row)
            row.update(full_nodes=len(p),half=int(sum(p[:,0]>=-1.e-13)),orbits=len(t),
                       moment_error=max(abs(moment(p,k)@u-moment(lattice()/15.,k).mean(axis=1))))
            require(row['moment_error']<1.e-11,'power moments')
            return row
    return None

def run(k,tries=12,limit=3):
    root=DATA/'DG08';guard=Guard(root)
    path=root/f'order_{k}.json'
    log=read(path) if path.exists() else dict(k=k,attempts=0,f_eval=0,rows=[],done=[],cpu=0.,elapsed=0.,tries=tries)
    for j,args in enumerate(options(k)):
        if j in log['done']:continue
        if len(log['rows'])>=limit:break
        start=perf_counter();cpu=process_time()
        row=attempt(k,args,np.random.default_rng([261226,k,j]),guard,log)
        if row:
            log['rows'].append(row)
            print(k,j,args,row['full_nodes'],row['half'],row['moment_error'],flush=True)
        log['cpu']+=process_time()-cpu;log['elapsed']+=perf_counter()-start
        log['done'].append(j)
        save(path,log)
        guard.tick(j+1,len(options(k)))
    print('order',k,'count',len(log['rows']),'trials',log['attempts'],'cpu',round(log['cpu'],3),flush=True)
if __name__=='__main__':
    for k in [4,5,6,7]:run(k)
