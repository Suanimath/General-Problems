"""Compare material candidates under the much tighter f4c clearance convention.
The response on this grid is diagnostic and does not determine eligibility.
"""
from q4_pivot import *
@lens.lru_cache(4)
def paths(m):
    d=read('models/fixed2.json');tight=read('models/f4c.json')
    d['slot']=tight['slot']=int(m)
    return CPU(d,14),CPU(tight,14),CPU(tight,13)
def prices(x,m):
    F,G,_=paths(m)
    Y,S=F(x,26,5)
    active=np.where(S[0]<2.e-6)[0]
    J=Y[1+geoid]/metric[geoid,None];C=S[1+geoid]/metric[geoid,None]
    g=2*(J@Y[0])
    mu,res=nnls(C[:,active],g)
    T,a=G(x,1,5)
    base=Y[0]@Y[0];v=T[0]@T[0]
    predicted=v-(a[0,active]-S[0,active])@mu
    lam=np.zeros(40);lam[active]=mu
    return base,predicted,lam,res
def cohort(sources=None):
    seen={}
    for label in sources or ['q4replay1','q4replay2','q4replay3','q4replay4','q4stage1p','q4pairOpt','q4ann1','q4ann10']:
        p=Path('models/'+label+'.npz')
        if not p.exists():continue
        with np.load(p)as f:
            I=f['I'][f['pick']]
            mode=f['mode'][f['pick']]if 'mode'in f else np.full(len(I),10 if label=='q4ann10'else 11)
            for z,v,m,x,g in zip(I,f['r'],mode,f['final'],f['g']):
                code=(int(m),*map(int,z))
                if g<-3.e-6 or not np.isfinite(v):continue
                if code not in seen or v<seen[code][0]:seen[code]=(v,x,label)
    for label in ['q4loc11','q4loc10','q4loc12']:
        p=np.load('models/'+label+'.npz');d=read('models/'+label+'.json')
        seen[(int(d['slot']),*map(int,p['i']))]=(np.linalg.norm(p['spot']),p['x'],label)
    return seen
def run(label='q4prices',n='22',sources=''):
    seen=cohort(sources.split(',') if sources else None);n=int(n)
    key=np.array(list(seen));m=key[:,0];I=key[:,1:]
    _,X,src=map(np.asarray,zip(*seen.values()))
    c,est,mu,res=map(np.asarray,zip(*(prices(x,v)for x,v in zip(X,m))))
    print('screen',len(X),'min estimate',est.min(),'max lambda',mu.max(),'residual',np.percentile(res,[0,50,100]))
    picks=set(np.argsort(est)[:n])
    for k in [11,10,12]:
        ix=np.where(m==k)[0]
        picks.update(ix[np.argsort(est[ix])[:n]])
        picks.update(ix[np.argsort(est[ix]-c[ix])[:3]])
    pick=np.array(sorted(picks,key=lambda v:est[v]))
    out=[]
    for idx in pick:
        _,F,P=paths(m[idx]);x=X[idx].copy()
        x,_=tune(x,P,180.,30,damping=1.e-5,it=4)
        x,_=tune(x,F,4500.,45,damping=1.e-5,it=5)
        x,_=tune(x,F,9.e4,18,damping=1.e-7,it=5)
        y,s=F(x,1,5)
        out.append((x,np.linalg.norm(y[0]),np.min(s[0])))
    Y,r,g=map(np.asarray,zip(*out))
    book=[]
    for j in np.argsort(r):
        idx=pick[j];mode=m[idx]
        v=dict(slot=int(mode),source=str(src[idx]),ids=desc(I[idx]),before=float(np.sqrt(c[idx])),pred_sq=float(est[idx]),
             after=float(r[j]),slack=float(g[j]),kkt_residual=float(res[idx]),lambda_gap=float(mu[idx,21]))
        book.append(v)
        if len(book)<=3 or str(src[idx]).startswith('q4loc'):print(v)
    np.savez_compressed('models/'+label+'.npz',I=I,mode=m,x=X,src=src,base=c,estimate=est,mu=mu,res=res,pick=pick,final=Y,r=r,g=g)
    save('runs/'+label+'.json',dict(screened=len(X),reoptimized=len(pick),source=sha('models/f4c.json'),table=book))
if __name__=='__main__':run(*sys.argv[1:])
