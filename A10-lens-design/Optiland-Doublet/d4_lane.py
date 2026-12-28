"""Constrained spherical-pupil lane, matched release and pupil-reversed controls."""
from d4_gpu import *
from d4_invariant import analyze
def experiment(src,dst,hold='0',amin='.49',limit='.7'):
    t=time.monotonic();m=int(hold)
    u=np.load('models/'+src+'.npz')
    I=u['I'];S=u['s'];X=u['z'].copy();H=u['kind'];idx=np.arange(len(X))
    if m==1:X[:,0]=np.minimum(X[:,0],-.00001)
    if np.isin(S,[10]).any():raise ValueError('external plane')
    plan=[(3,4,42,1.8,.018),(4,5,33,8.,.009),(6,8,25,67.,.003),(8,12,19,390.,.003)]
    prior=analyze(X,G[I],True)
    print('start',len(X),np.sum(prior['covered']),flush=True)
    reports=[];led=[]
    for stage,(n,b,it,scale,lm) in enumerate(plan):
        if stage>0:
            # Retain good points in each family and both high-/low-dispersion orientations.
            q=[0,152,70,27][stage]
            rank=[]
            for k in np.unique(H):
                for flag in (True,False):
                    col=np.flatnonzero((H==k)&((V[I[:,0]]>V[I[:,1]])==flag)&(R<1.e8))
                    rank.extend(col[np.argsort(R[col])[:q]])
            if not rank:break
            X=X[rank].copy();S=S[rank];I=I[rank];H=H[rank];idx=idx[rank]
        R,M=solve(X,I,S,n,b,it,1.e-5,float(amin),scale,lm,float(limit),1,m,-.00001)
        key=np.argsort(R)
        HH=analyze(X,G[I],True)
        ref=np.where(S==1,0,np.where(S==2,1,2))
        shift=HH['shift'][np.arange(len(ref)),ref]
        kk=S==4
        if kk.any():
            p=X[:,3]*10./G[I[:,0],1];g=X[:,4]*10.*X[:,7];e=1.+p*X[:,1]*.01*(G[I[:,0],1]-1.)
            shift[kk]=-((p+g*e)/(HH['heights'][:,0]+g*HH['u'][:,1]))[kk]
        shift[S==0]=-sag(X[S==0,0]*.01,6.25**2)

        result=dict(grid=[n,b],iterations=it,count=len(X),ok=int((R<1.e8).sum()),evals=int(M[:,30].sum()),
                    best=float(R[key[0]]),slack=float(M[key[0],27]),focal=float(M[key[0],9]),A=float(M[key[0],16]),
                    shift=float(shift[key[0]]),reversed=int(((shift>0.)&(R<1.e8)).sum()),elapsed=time.monotonic()-t)
        print('step',dst,stage,result,flush=True)
        led.append(np.column_stack((idx,H,S,shift,R,M[:,[16,26,27,28,29,30]])))
        reports.append(result)
        args=dict(z=X[key],I=I[key],s=S[key],cost=R[key],meta=M[key],idx=idx[key],src=src,shift=shift[key])
        np.savez('models/'+dst+'.npz',**args)
    checked=[]
    for j in range(min(30,len(args['z']))):
        if args['cost'][j]>1.e9:break
        x,i,s=args['z'][j],args['I'][j],int(args['s'][j])
        try:
            y,v,r=trace(x,i,s,16,32)
            checked.append(dict(row=j,pair=[names[k]for k in i],score=float(y@y),slack=float(min(v)),
                       A=r[16],slot=s,shift=float(args['shift'][j]),fc=float(r[10]),EFL=r[9]))
        except ArithmeticError:continue
    np.savez_compressed('runs/'+dst+'_ledger.npz',*led)
    P.joinpath(dst+'_route.json').write_text(json.dumps(dict(src=src,hold=m,amin=float(amin),plan=plan,stages=reports,
                 verified_16=checked,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()),indent=1)+'\n')
if __name__=='__main__':experiment(*sys.argv[1:])

