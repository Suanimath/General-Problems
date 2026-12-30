"""Shape selection and a matched-budget comparison of two ways to open
an air space. The physical endpoint is independent of the continuation.
"""
from d5_slit import *
from d5_fit import assess
from d4_native import V
def cuts(tag='d5_cuts',file='r2bondfit',take='0',seed='96021',nn='4',mm='7'):
    assert not Path('models/'+tag+'.npz').exists()
    tic=time.monotonic()
    rng=np.random.default_rng(int(seed));x,i,s=bond(file)
    ids=np.flatnonzero(np.isin(s,[5,15]))
    if int(take):ids=np.sort(rng.choice(ids,min(len(ids),int(take)),replace=False))
    rows=[];errors=[];base=[];counter=0;passes=0
    for j in ids:
        z=x[j];b=i[j]
        sl=slot(s[j],0)
        try:
            a=Shell(z,b,sl,int(nn),int(mm))
        except ArithmeticError:continue
        if not np.isfinite(a.score):continue
        base.append([j,a.score,a.zfirst,a.zlast])
        for side in [0,1]:
            T=z[3+2*side]*10.
            if T<=2.0001:continue
            block=[]
            for frac in [.0002,.002,.012,.046,.13,.38,.72,.96]:
                g=(T-2.0001)*frac
                # Flat, concentric, near-cemented and irregular shapes.
                for curv in [0.,z[1]/100.,z[1]/100.+.0009*(1-2*side),*(rng.uniform(-.08,.08,5))]:
                    zz=split(z,side,g,curv);counter+=1
                    try:
                        h=a.width(side,g,curv)
                        if h[3]<0. or h[-1]<.02 or not np.all(np.isfinite(h)):continue
                        r,gs,q=point(zz,b,sl,side,0.,int(nn),int(mm))
                        if min(gs[[8,9,10,12,13,14,16,17,21,22,23]])< -1.e-6:continue
                    except ArithmeticError:continue
                    # Correcting the fourth curvature is part of the derivative.
                    if abs(r@r-a.score)>2.e-7*(1.+a.score):raise RuntimeError((j,r@r,a.score))
                    passes+=1
                    # Large slopes alone need not extrapolate. Include a
                    # common-bundle squared-norm term for short, useful steps.
                    try:
                        rr=point(zz,b,sl,side,1.e-6,int(nn),int(mm))[0]
                        d=(rr-r)*1.e6;norm=d@d
                    except ArithmeticError:continue
                    eta=-(h[0]/2.)/max(1.e-24,norm)
                    e=min(1.,max(0.,eta))
                    predicted=h[0]*e+norm*e**2
                    den=np.linalg.norm(d)*np.linalg.norm(r)
                    err=abs(h[0]-2*d@r)/max(den,.001)
                    errors.append(err)
                    pnorm=np.linalg.norm(a.shape[3:6])
                    block.append((zz,b,sl,j,side,h[0],predicted,norm,eta,g,curv,h[3],h[4],a.score))
            if not block:continue
            score=np.array([row[5:]for row in block])
            # Keep the best linear response, best alignment with current
            # residual, shortest near-contact candidate, a flat and a control.
            groups=np.array([np.argmin(score[:,0]),np.argmin(score[:,1]),
                np.argmin(score[:,1]+score[:,4]/T*a.score*.002),
                np.argmin(abs(score[:,5])*100.+score[:,1]),rng.integers(len(block))])
            for pos,id0 in enumerate(groups):
                rows.append((*block[id0],pos))
        if len(base)%60==0:print('parents',len(base),'cuts',counter,'valid',passes,flush=True)
    x,i,s,idx,side,*data,kind=map(np.array,zip(*rows))
    assert len(i)
    d=np.column_stack(data);group=side*5+kind
    out=dict(parent=file,seed=int(seed),proposed=counter,optical=passes,parents=len(base),
        max_reverse=np.max(np.asarray(base)[:,2:],0).tolist(),
        one_sided_quantiles=np.quantile(errors,[.5,.9,.99,.999,1.]).tolist(),retained=len(x),
        unique_cuts=len(np.unique(np.column_stack([x[:,:6],i,side]),axis=0)),
        negative=int((d[:,0]<0.).sum()),front_negative=int(sum(V[i[:,0]]<V[i[:,1]])),
        groups=np.bincount(group).tolist(),elapsed=time.monotonic()-tic)
    print(out,flush=True)
    np.savez_compressed('models/'+tag+'.npz',z=x,I=i,s=s,idx=idx,side=side,kind=kind,R=d,group=group)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
plans=dict(short=[(2,4,20,.8,.04),(3,5,21,1.8,.018),(4,8,29,12.,.008),(6,10,28,95.,.003)],
        normal=[(3,4,28,.7,.035),(3,6,28,1.6,.019),(4,8,32,10.,.008),(7,12,35,120.,.0025)])
schedule={'direct':(1.,1.,1.,1.),'open':(.075,.34,.72,1.),'mid':(.25,.63,1.,1.),'slow':(.025,.16,.58,1.)}
def evolve(src='d5_cuts',tag='d5_open',quota='40',plan='short',arms='direct,open,mid'):
    assert not Path('models/'+tag+'.npz').exists()
    u=np.load('models/'+src+'.npz');dev=os.getenv('DEVICE_RMS')=='gpu'
    cfg=plans[plan];q=int(quota)
    rng=np.random.default_rng(266)
    a=[rng.choice(np.flatnonzero(u['group']==g),min(q,sum(u['group']==g)),replace=False)
           if q else np.flatnonzero(u['group']==g) for g in np.unique(u['group'])]
    sel=np.concatenate(a);X,I,S,side,kind=(u[k][sel]for k in ('z','I','s','side','kind'))
    tic=time.monotonic()
    info=dict(src=src,digest=hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest(),plan=cfg,seed=266,
        quota=q,hardware='CPU FP64',count=len(sel),arms={},paired={})
    if dev:
        import cupy as cp
        info['hardware']=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()+' FP64'
        info['duty']=float(os.environ['RMS_DUTY'])
        assert not np.any(S==4)
        info['validation']=[]
        for b in (0,1):
            for stage in (0.,.34,1.):
                ix=np.flatnonzero(side==b)[::13]
                a,p=solve(X[ix].copy(),I[ix],S[ix],b,stage,3,5,0)
                v,u=solve(X[ix].copy(),I[ix],S[ix],b,stage,3,5,0,on_gpu=True)
                both=(a<1.e8)&(v<1.e8)
                loss=np.abs(p[both,26]-u[both,26])/np.maximum(.001,p[both,26])
                rec=dict(side=b,stage=stage,total=len(ix),valid=int(sum(both)),mismatched=int(np.count_nonzero((v<1.e8)!=(a<1.e8))),
                         max_relative=float(np.max(loss,initial=0.)))
                print('preflight',rec,flush=True)
                assert rec['valid']>0 and rec['mismatched']==0 and rec['max_relative']<1.e-7
                info['validation'].append(rec)

    keep=[]
    for code,arm in enumerate(arms.split(',')):
        x=X.copy();stages=[];C=np.zeros(len(x));M=np.zeros((len(x),32))
        for j,((n,m,k,mu,damp),stage)in enumerate(zip(cfg,schedule[arm])):
            for b in (0,1):
                ids=np.flatnonzero(side==b)
                for start in range(0,len(ids),768):
                    l=ids[start:start+768]
                    z=x[l].copy(order='C')
                    c,m0=solve(z,I[l],S[l],b,stage,n,m,k,mu,damp,eps=2.e-7 if j==3 else 1.e-5,on_gpu=dev)
                    C[l]=c;M[l]=m0;x[l]=z
            good=C<1.e8
            pos=int(np.argmin(C))
            row=dict(t=stage,n=n,m=m,steps=k,count=len(x),valid=int(sum(good)),best_cost=float(C[pos]),
                budget_per_row=1+9*k if dev else 2+15*k,elapsed=time.monotonic()-tic,
                calls=int(M[:,30].sum()),valid_row_calls=int(M[good,30].sum()),slack=float(M[pos,27]))
            print(arm,stage,len(x),row['valid'],row['best_cost'],round(row['elapsed'],2),flush=True)
            stages.append(row)
            if stage<1. and good.any():
                # Each checkpoint is tagged as synthetic and contains the
                # actual stage and side of every row. Only the air endpoint
                # is ever written to the directory of physical designs.
                ix=np.flatnonzero(good)
                ix=ix[np.argsort(C[ix])]
                tmp=Path(f'runs/{tag}_synthetic_{arm}_{j}.npz')
                np.savez_compressed(tmp,stage=stage,z=x[ix],I=I[ix],s=S[ix],side=side[ix],
                    row=sel[ix],C=C[ix],slack=M[ix,27],score=M[ix,26],meta=M[ix])

        # Re-read the endpoint with NO auxiliary kernel, using a denser grid.
        costs=np.full(len(x),np.inf);slack=np.full(len(x),-1.e20)
        for idx in np.flatnonzero(C<1.e8):
            try:
                r,g,aux=ref.trace(x[idx],I[idx],S[idx],9,16)
                costs[idx]=r@r;slack[idx]=min(g)
            except ArithmeticError:continue
        good=(slack>=-2.e-7)&np.isfinite(costs)
        comp=np.where(good,costs,1.e20)
        pos=int(np.argmin(comp))
        order=np.argsort(comp)
        info['arms'][arm]=dict(stages=stages,count=int(sum(good)),best_search=float(comp[pos]),
              best=[names[y]for y in I[pos]],side=int(side[pos]),kind=int(kind[pos]),rows=assess(x,I,S,order[:8]),
              by_kind=[[int(sum(good&(kind==j))),float(np.min(comp[kind==j],initial=1.e20))]for j in range(5)])
        print('air check',arm,sum(good),comp[pos],info['arms'][arm]['best'],flush=True)
        if not code:baseline=comp.copy()
        else:
            both=(baseline<1.e10)&(comp<1.e10)
            info['paired'][arm]=dict(both=int(sum(both)),win=int(sum((comp+1.e-8<baseline)&both)),
               loss=int(sum((baseline+1.e-8<comp)&both)),new_only=int(sum((comp<1.e10)&(~both))),
               old_only=int(sum((baseline<1.e10)&(~both))))
        keep.append((x,I,S,side,kind,sel,np.full(len(sel),code),np.column_stack([C,costs,slack]),comp))
        X0,I0,S0,s0,k0,id0,arms0,R0,r0=[np.concatenate(h)for h in zip(*keep)]
        o=np.argsort(r0)
        dst=Path('models/'+tag+'.npz');tmp=dst.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,z=X0[o],I=I0[o],s=S0[o],group=(arms0*10+5*s0+k0)[o],row=id0[o],R=R0[o],arm=arms0[o])
        tmp.replace(dst)
        info['elapsed']=time.monotonic()-tic
        Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
