"""Use elemental chromatic moments for physical design. Auxiliary glasses or
embedded shells are *only* used to compute proposed response coordinates.
All returned candidates have real ordered catalogue indices and a genuine air gap.
"""
from d5_colours import *
from d4_projection import inv
from d5_stationary import ranks
def seeds(key,j=0):
    if key.startswith('mix'):
        stage=int(key[3:])
        y=json.loads(Path('runs/d4pRJ_mixture.json').read_text())['records'][stage]
        x=np.array(y['geometry']);g=np.array(y['h']).reshape(2,3)@inv.T
        r,h,u=ref.trace(x,g,10,8,16)
        assert abs(r@r-y['score'])<1.e-4
        return x,g,0,1.,r@r
    if key.startswith('shell/'):
        _,src,r=key.split('/')
        t=int(r)
        f=np.load('runs/'+src+'.npz')
        return f['z'][t],G[f['I'][t]],int(f['side'][t]),float(f['stage']),float(f['score'][t])
    x,i,s=load(key)
    r,_,_=ref.trace(x,i,s)
    return x,G[i],0,1.,r@r

def pick(info,I,X,mode,group,index,cap,slot=-1,other=False,tf=.0):
    f=X[:,8]+100.
    r,Y,c=inverse(info,mode,20.,dev=not host)
    initial=len(r)
    ok=viable(Y,I[r],f[r])
    r=r[ok];Y=Y[ok]
    A=recover(Y,I[r],f[r])
    diff=np.max(abs(A[:,:6]-X[r,:6])/(1.+abs(X[r,:6])),axis=1)
    good=(diff>1.e-5)if other else (diff>=tf)
    r=r[good];Y=Y[good];A=A[good];diff=diff[good]
    s=(np.where(A[:,0]>=0.,10,0) if slot<0 else np.full(len(A),slot)).astype(np.int32)
    q=assess0(A,I[r],s)
    valid=q[:,0]<1.e8
    stats=np.array([len(I),initial,len(r),sum(valid),sum(valid&(q[:,2]>-2.e-7)),
         sum(q[:,0]<.005),sum(valid&(q[:,1]<.00430)),sum(c>=2)],int)
    meta=np.column_stack([index[r],c[r],np.full(len(r),mode),Y[:,[3,4,9]],diff])
    vals=keep((A,I[r],s,np.full(len(r),group),q,meta),cap)
    return vals,stats
def unpack(group,slot):
    return group*20+slot+1
def roundtrip(row,X,I,mode):
    y=describe(X,G[I])
    q=np.column_stack([y[:,:4],xy(y,mode)])
    return np.max(abs(q-row[:,2:]),0)
def twins(tag='d5_twins',cap='600',modes='01',slots='-1'):
    assert not Path('models/'+tag+'.npz').exists()
    report=dict(start=time.monotonic(),device='CPU'if host else 'CUDA',runs=[])
    X,I,idx,src=pools()
    T=describe(X,G[I])
    ok=np.all(np.isfinite(T),1)&(abs(T[:,6])<20.)&(T[:,5]>.2)&(T[:,5]<6.)&(np.max(abs(T),axis=1)<2.e3)
    take=np.flatnonzero(ok);X=X[take];I=I[take];T=T[take]
    N=int(cap);groups=[]
    for mode in map(int,modes):
        raw=np.column_stack([G[I,1],T[:,:4],xy(T,mode)])
        for slot in map(int,slots.split(',')):
            g=unpack(mode,slot)
            a,count=pick(raw,I,X,mode,g,take,N,slot,True)
            if a[0].size:
                rows=np.searchsorted(take,a[5][:,0])
                err=roundtrip(raw[rows],a[0],a[1],mode)
                assert err.max()<1.e-5
                groups.append(a)
            else:err=np.zeros(6)
            rec=dict(mode=mode,slot=slot,group=g,count=count.tolist(),maxerr=err.tolist(),retained=len(a[0]),
                best=float(np.min(a[4][:,0],initial=1.e20)))
            print(rec,flush=True);report['runs'].append(rec)
            if groups:commit(tag,report,groups)

variants=dict(full=(1.,1.e-8,'split'),regular=(1.,.00095,'split'),split=(0.,.001,'split'),
         half=(.36,.00053,'split'),mixed=(.45,.0,'mixed'),hold=(0.,.0,'fixed'),balance=(0.,.0,'balanced'),
         scale=(1.,.0,'scaled'),scale2=(.55,.0,'scaled'))
def sweep(tag='d5_transplant',ab='d5_bestApex,mix2',sample='16384',cap='64',seed='5369',
          methods='full,split,half,scale',modes='01',slot='-1',change='0',flex='0'):
    assert not Path('models/'+tag+'.npz').exists()
    N=int(cap);q=int(sample);pa=pairs(1);fside=int(slot)
    report=dict(start=time.monotonic(),device='CPU'if host else 'CUDA',seed=int(seed),sample=q,
         methods=methods,modes=modes,slot=fside,change=change,flex=flex,runs=[])
    groups=[]
    for j,key in enumerate(ab.split(',')):
        x,gl,side,stage,obs=seeds(key,j)
        T=describe(x,gl,side,stage)[0]
        # A physical solution must have the Abbe order fixed by its actual
        # first-element power. Both orders can be sampled by explicit option.
        sgn=1 if dec(gl)[0][0]<dec(gl)[0][1] else -1
        if int(flex):sgn=-sgn if int(flex)==-1 else 1
        ids=np.arange(len(pa))if not q or q>=len(pa) else np.random.default_rng(int(seed)+j).choice(len(pa),q,replace=False)
        print('source',key,sgn,obs,len(ids),flush=True)
        for what in methods.split(','):
            for mode in map(int,modes):
                group=len(report['runs'])
                alpha,reg,style=variants[what]
                counts=np.zeros(8,int);a=None
                for k in range(0,len(ids),49152):
                    ii=ids[k:k+49152]
                    I=pa[ii,::sgn]
                    pts=assign(T,gl,I,mode,alpha,reg,style)
                    # Optionally exclude re-using both incumbent materials.
                    if int(change):
                        same=np.all(G[I]==gl[None,:,:],axis=(1,2))
                        same0=np.all(G[I]==G[load('d5_bestApex')[1]][None,:,:],axis=(1,2))
                        keep0=~(same|same0)
                        ii,I,pts=ii[keep0],I[keep0],pts[keep0]
                    X=np.broadcast_to(x,(len(I),9))
                    cur,num=pick(pts,I,X,mode,group,ii,2*N,fside)
                    counts+=num
                    if len(cur[0]):a=merge(a,cur,4*N)
                best=None;err=[];retained=0
                if a is not None:
                    a=keep(a,N)
                    rows=assign(T,gl,a[1],mode,alpha,reg,style)
                    err=roundtrip(rows,a[0],a[1],mode)
                    assert err.max()<1.e-5
                    err=err.tolist();best=float(a[4][:,0].min());retained=len(a[0]);groups.append(a)
                rec=dict(base=key,synthetic=float(stage),side=side,source_score=float(obs),order=sgn,T=T.tolist(),
                   method=what,args=[alpha,reg,style],mode=mode,group=group,counts=counts.tolist(),best=best,retained=retained,err=err)
                report['runs'].append(rec)
                print(j,what,mode,counts.tolist(),retained,best,round(time.monotonic()-report['start'],1),flush=True)
                if groups:commit(tag,report,groups)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

