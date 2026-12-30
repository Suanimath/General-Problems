"""Finite skew air-line matching vs paraxial and fixed-gap controls.
The only material search space used here is the locked real catalogue.
A shared optical budget is assigned after the different initial proposals.
"""
from d5_airbend import *
def screen(d,I,rows,method,group,limit,slot,scenario=0):
    L=G[I];T=aim(d,L,method)
    y,p=inverse_chart(T,L)
    f=d['f']
    good=np.isfinite(y).all(1)&(abs(y[:,9])>1.e-9)
    with np.errstate(all='ignore'):
        good&=viable(y,I,f)&(np.abs(p[:,4:]).max(1)<2.e-7)
    take=np.flatnonzero(good)
    X=recover(y[take],I[take],f)
    S=np.full(len(X),slot,np.int32)if slot>=0 else np.where(X[:,0]>=0.,10,0).astype(np.int32)
    R=assess0(X,I[take],S,2,4)
    valid=(R[:,0]<1.e8)
    info=np.array([len(I),np.sum(np.isfinite(y).all(1)),len(X),sum(valid),
            sum(valid&(R[:,2]>-1.e-8)),sum(valid&(R[:,1]<.005)),sum(valid&(R[:,1]<.0043))],int)
    meta=np.column_stack((rows[take],T[take],p[take,:2],y[take,9]))
    return keep((X,I[take],S,np.full(len(S),group),R,meta),limit),info
def run(tag='d5_airA',keys='d5_bestApex,mix2',num='19600',cap='64',seed='149017',
        methods='fixed,small,edge,back,skew,blue,red,outer:1:.5,edge:1:1,small:1:1',slots='10',omit='1'):
    assert not Path('models/'+tag+'.npz').exists()
    tic=time.monotonic();q=int(num);N=int(cap)
    log=dict(start=tic,keys=keys,device='CPU'if host else 'CUDA',runs=[],sample=q,
      seed=int(seed),methods=methods,slots=slots,omit=int(omit),budget=N,
      processes=['eligible order','regular','screen geometry','rays','in-grid','lt5','lt43'])
    groups=[];exc=load('d5_bestApex')[1]
    for ia,key in enumerate(keys.split(',')):
        d=airsource(key)
        side=1 if actual(d['x'],d['L'])[0][0,0]>0 else -1
        pool=pairs(side)
        ids=np.arange(len(pool))if not q or q>=len(pool)else np.random.default_rng(int(seed)+ia).choice(len(pool),q,replace=False)
        if int(omit):
            rows=pool[ids]
            ids=ids[(rows!=exc).any(1)&(G[rows]!=d['L']).any((1,2))]
        sig=hashlib.sha256(ids.tobytes()).hexdigest()
        for slot in map(int,slots.split(',')):
            d['slot']=slot
            for meth in methods.split(','):
                t=time.monotonic();idx=len(log['runs']);a=None;stats=np.zeros(7,np.int64)
                for start in range(0,len(ids),24576):
                    ix=ids[start:start+24576]
                    b,counts=screen(d,pool[ix],ix,meth,idx,N*2,slot)
                    if len(b[0]):a=merge(a,b,N*4)
                    stats+=counts
                best=None;delta=None;length=0
                if a is not None:
                    a=keep(a,N);groups.append(a);length=len(a[0]);best=float(a[4][:,0].min())
                    inv=chart_forward(a[0],G[a[1]])
                    delta=np.max(abs(inv-a[5][:,1:7]),0).tolist()
                    assert max(delta)<2.e-7
                rec=dict(group=idx,key=key,score=float(d['score']),chart=d['chart'].tolist(),method=meth,
                        slot=slot,order=side,rows=sig,counts=stats.tolist(),kept=length,
                        best=best,error=delta,wall=time.monotonic()-t)
                log['runs'].append(rec)
                if groups:commit(tag,log,groups)
                print(idx,key,meth,slot,stats.tolist(),best,round(rec['wall'],2),flush=True)
    assert groups
if __name__=='__main__':run(*sys.argv[1:])
