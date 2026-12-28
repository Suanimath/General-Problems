"""Recover optima with matched photon paths on the three-colour pupil.
Variant 0 changes only cubature, 1 also changes the last 32 optimizations,
2 reinvests the ray savings in more shapes. Variant 3 is the original.
The finite-ray inputs are the same, taken before numerical ranking.
"""
import r3_fastpupil as fp
import r3_pivot as inv
import r3_mp_gpu as mp
from r3_physical import *
from base import grid


FINAL=(((6,6),8,12.,.002,1.5),((9,9),9,120.,1.e-5,.55),(0,7,1500.,1.e-8,.08))
BUDGET=25919136


def terms(mode):
    assert 0<=mode<=3
    main,k=(1824,80)if mode==2 else(512,32)
    ns=(2,3,4)
    N=[3*len(fp.table(n))for n in ns]if mode!=3 else[9*u*v for j,(u,v),*l in SCHEDULE]
    assert N==([30,57,96]if mode!=3 else[81,180,180])
    dense=2*9*len(grid(5)[0])
    after=(sum((j+1)*3*len(fp.table(n))for n,j,*u in FINAL)+dense if mode in (1,2)else
       9*(sum(11*j*len(grid(n)[0])for n,j in [(2,10),(3,10),(4,8),(5,6)])+len(grid(5)[0])))
    slots=[4096*N[0],main*sum((j+1)*a for a,(j,*l)in zip(N,SCHEDULE)),main*dense,k*after]
    assert (sum(slots)==BUDGET if mode>=2 else sum(slots)<BUDGET)
    return dict(main=main,polished=k,pre=N,slots=slots,total=sum(slots))


def quick(z,g,num,grid,penalty,lam,step):
    n={0:2,18:2,19:3,13:4}[num]
    return fp.flow(z,g,num,n,penalty,lam,step)


def fit(P,a,mode):
    b=terms(mode)
    if mode in (0,3):
        u=mp.refit(P,a,update=steps if mode==3 else quick)
        u['stages']=SCHEDULE if mode==3 else [(cfg[0],j,*cfg[2:])for cfg,j in zip(SCHEDULE,(2,3,4))]
        return u
    s=time.monotonic()
    p=P[a['index']]
    Z=cp.asarray(a['value'][:,:9].copy());g=cp.asarray(G[p])
    h=quick(Z,g,0,(3,3),.75,.45,2.2)
    val=h[:,9].get()
    chosen=np.argsort(val,kind='stable')[:b['main']]
    assert val[chosen[-1]]<1.e16
    t=time.monotonic()
    # Re-evaluate the actual candidates at each switch. The state is reset.
    y=cp.asarray(a['value'][chosen,:9]);q=cp.asarray(G[p[chosen]])
    for cfg in SCHEDULE:quick(y,q,*cfg)
    d,c,v,good=full_gpu(y,p[chosen])
    cost=np.where(good,c+np.maximum(0.,v)**2*1.e4,np.inf)
    pos=np.argsort(cost,kind='stable')[:b['polished']]
    assert np.isfinite(cost[pos]).all()
    i=p[chosen[pos]]
    t2=time.monotonic()
    y=cp.asarray(d[pos]);q=cp.asarray(G[i])
    for n,j,*par in FINAL:fp.flow(y,q,j,n,*par)
    z,w,e,valid=full_gpu(y,i)
    # Never lose a feasible design to a later trial failing a dense check.
    keep=(good[pos]&(v[pos]<=0.))&((~valid)|(e>0.)|(w>c[pos]))
    z[keep]=d[pos][keep];e[keep]=v[pos][keep];w[keep]=c[pos][keep];valid[keep]=True
    r=20.*np.sqrt(np.maximum(w,0.))
    k=np.argsort(np.where(valid&(e<=0.),r,np.inf),kind='stable')
    assert valid[k[0]]and e[k[0]]<=0. and np.max(abs(z[:,8]-.999997))<2.e-9
    a.update(cost=val,stage=chosen,dense=d,merit=c,v=v,live=good,sel=pos[k],z=z[k],pair=i[k],
             r=r[k],viol=e[k],checked=valid[k],reverted=keep[k])
    return dict(first=len(chosen),stages=[(cfg[0],j,*cfg[2:])for cfg,j in zip(SCHEDULE,(2,3,4))],
             polish=FINAL,eligible=int(((e<=0.)&valid).sum()),best=float(w[k[0]]),
             best_glass=[names[t]for t in i[k[0]]],raw=float(val[chosen[0]]/400.),
             rank_s=t-s,opt_s=time.monotonic()-t,last_s=time.monotonic()-t2,finite=int((val<1.e16).sum()),
             reverted=int(keep.sum()))


def run(tag='r3packed',src='r3pv',modes='12',codes='all'):
    assert tag!=src
    t=time.monotonic()
    kernel=sha256(fp.source().encode()).hexdigest()
    assert read('runs/r3fastCheck.json')['kernel']==kernel
    P=inv.reference()
    keys=[str(i)+str(j)+str(k)for i in range(2)for j in range(2)for k in range(4)]
    if codes!='all':keys=codes.split(',')
    for loc,code in enumerate(keys):
        head=src+'_'+code
        f=Path('runs/'+head+'.npz')
        d=read(f.with_suffix('.json'))
        assert sha256(f.read_bytes()).hexdigest()==d['file']and d['screen_cap']==4096
        A=np.load(f)
        p=P if code[0]=='0'else P[:,::-1].copy()
        assert digest(p)==d['pairs']
        for u in np.roll(list(map(int,modes)),loc%len(modes)):
            mode=int(u)
            title=tag+str(mode)+'_'+code
            path=Path('runs/'+title+'.npz')
            b=terms(mode)
            if path.with_suffix('.json').exists():
                old=read(path.with_suffix('.json'))
                assert old['budget']==b and old['input']==d['file']and old['kernel']==kernel
                assert sha256(path.read_bytes()).hexdigest()==old['file']
                print('reuse',title);continue
            a={k:A[k]for k in ('index','value')}
            assert len(a['index'])==4096
            r=fit(p,a,mode)
            if mode==3:
                for key in a:assert np.array_equal(a[key],A[key],equal_nan=True),key
            np.savez_compressed(path,**a)
            r.update(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                 tag=title,kernel=kernel,source=head,input=d['file'],mode=mode,
                 budget=b,file=sha256(path.read_bytes()).hexdigest())
            assert d['device']==r['device']
            path.with_suffix('.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
            print(title,r['best'],r['best_glass'],r['eligible'],r.get('reverted'),b['total'],round(time.monotonic()-t,3))
        A.close()


if __name__=='__main__':run(*sys.argv[1:])

