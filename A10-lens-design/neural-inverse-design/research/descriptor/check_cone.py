"""Validate compressed halfspace certificates. The host oracle solves only
small convex quadratic equations. The optional optical fixtures are CUDA.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import os
import numpy as np
import quadprog
from base_dg import DATA,ROOT,require,save,read
from gpu_runtime import digest
from cone_fit import STEPS,whiten,device
from pairing import profile

def refpass(V,eta,init,steps,refine):
    # Full multiplier vectors for testing, no compression. Keep the most
    # violated constraint, then optimize in the two-ray cone if enabled.
    p=V.T@init
    b=eta@init
    y=init*(np.clip(b/(p@p),0.,64.) if p@p>0. else 0.)
    def objective(v):
        w=v@V
        return 2.*(eta@v)-w@w
    path=[max(0.,objective(y))]
    for _ in range(steps):
        z=V.T@y
        gap=eta-V@z
        k=int(np.argmax(gap))
        e=np.zeros(len(eta));e[k]=1.
        d=V[k]@V[k]
        choices=[y+max(0.,gap[k]/d)*e]
        if refine:
            choices.append(max(0.,eta[k]/d)*e)
            gram=np.array([[z@z,z@V[k]],[z@V[k],d]])
            if np.linalg.det(gram)>1.e-10*gram[0,0]*gram[1,1]:
                a,f=np.linalg.solve(gram,[eta@y,eta[k]])
                if 0<=a<=8 and f>=0:choices.append(a*y+f*e)
        y=max(choices,key=objective)
        if refine:
            t=V.T@y
            y*=np.clip((eta@y)/(t@t),0.,64.)if t@t>0. else 0.
            t=V.T@y
            require(eta@y-t@t>=-1.e-9*max(1.,t@t),'radial condition')
        require(np.min(y)>=0. and objective(y)>path[-1]-1.e-9*(1.+abs(path[-1])),'nonnegative ascent')
        path.append(max(path[-1],objective(y)))
    return np.asarray(path)

def gap_stats(gold,costs,names):
    covered=min(len(gold),10)
    pool=min(48,max(covered,len(gold)//10))
    top=set(np.argsort(gold,kind='stable')[:covered])
    out={}
    for name,z in zip(names,costs):
        ix=np.argsort(z,kind='stable')
        slack=gold-z
        worst=float(np.min(slack)/max(1.,np.max(abs(gold))))
        require(worst>=-5.e-10,'inconsistent supporting lower bound')
        out[name]=dict(min_gap=float(min(slack)),avg_gap=float(np.mean(slack)),min_scaled=worst,
                       winner_rank=int(np.flatnonzero(ix==np.argmin(gold))[0])+1,
                       top_recalled=len(top&set(ix[:pool])),pool=pool,k=covered)
    return out

def algebra(acc=None,cases=24):
    rng=np.random.default_rng(20261226)
    errors=Counter()
    tally=[]
    total=0
    def check(name,a,b):
        err=float(np.max(abs(a-b)/np.maximum(1.,abs(b))))
        errors[name]=max(errors[name],err)
        require(err<1.e-9,name+' '+str(err))
    for z in range(cases):
        d=(3,10,18,30)[z%4]
        ra=2*d+11;rows=(16,32,33,75,127,144)[z%6]
        m,n=7+z%3,6+z%5
        J=rng.normal(size=(ra,d))
        if z%2==0:J[:,1]=J[:,0]
        mu=.18;rho=.3
        H=J.T@J+mu**2*np.eye(d)
        C=rng.normal(size=(rows,d))
        e=np.ones(rows)
        e[:4]=0.
        C[2:4]=-C[0:2]  # exact opposing box constraints
        C[-2]=C[-1]      # parallel constraints with distinct RHS
        y=rng.random(rows) if z%3 else np.zeros(rows)
        L,R=[rng.normal(size=(k,ra))for k in [m,n]]
        u,v=[rng.normal(size=(k,rows))for k in [m,n]]
        for h in (u,v):h[:,:4]=np.abs(h[:,:4])+.1
        parts=whiten(J,mu,rho,C,e,y,L,R,u,v)
        T,left,right,l0,r0,init=parts
        raw=np.column_stack([np.linalg.solve(np.linalg.cholesky(H),C.T).T,e/rho])
        norm=np.linalg.norm(raw,axis=1)
        check('unit',np.linalg.norm(T,axis=0),np.ones(rows))
        check('warm',T@(y*norm),init)
        A,B,_,_=profile(L,R,J,mu)
        D=np.column_stack([C,e])
        Q=np.eye(d+1);Q[:d,:d]=H;Q[-1,-1]=rho**2
        yes=[];no=[];gold=[];origin=[];base=[]
        for i in range(m):
            for j in range(n):
                r=L[i]+R[j];h=u[i]+v[j]
                g=J.T@r
                x=np.linalg.solve(H,g)
                eta=left[i]+right[j]
                check('rhs',eta,(C@x-h)/norm)
                check('warm_rhs',eta@(norm*y),l0[i]+r0[j])
                c=r@r-g@x
                p=A[i]+B[j]
                check('base',c,p@p)
                base.append(c)
                solution=quadprog.solve_qp(Q,np.r_[-g,0.],D.T,-h)[0]
                s=r+J@solution[:-1]
                optimum=s@s+mu**2*(solution[:-1]@solution[:-1])+(rho*solution[-1])**2
                W=T.T
                yes.append(c+refpass(W,eta,norm*y,STEPS,True))
                no.append(c+refpass(W,eta,norm*y,STEPS,False))
                origin.append(c+2.*eta@(norm*y)-init@init)
                gold.append(optimum)
        a=np.array(yes);b=np.array(no);g=np.array(gold);base=np.array(base)
        require(np.min(a[:,0]-origin)>=-1.e-9 and np.min(a[:,0]-base)>=-1.e-9,'ray scaling')
        if acc:
            ids=np.arange(m*n)
            check('refine_cuda',device(acc,parts,ids,base,refine=True),a)
            check('simple_cuda',device(acc,parts,ids,base,refine=False),b)
        tally.append(gap_stats(g,[base,origin,a[:,0],b[:,-1],a[:,-1]],['free','anchor','ray','add','cone']))
        total+=len(g)
    return dict(cases=cases,pairs=total,steps=STEPS,errors=dict(errors),statistics=tally)

def fixtures(accel,score):
    from gpu_bundle import DeviceSearch
    from search_cost import Meter
    from half_pair import Plane
    from image_dg import point
    meter=Meter(dict(calls=250000,gradients=100,wall_cap=1800,cpu_cap=1800))
    meter.lanes=39
    L=DeviceSearch(accel,meter)
    trials=[]
    for index,(name,v) in enumerate(list(read(DATA/'DG32/subset.json').items())[:4]):
        require(abs(score(v)['delta'])<1.e-10,'fixture F')
        z,g=point(v)
        P=Plane(L,z)
        a=P.sides(False,'ray',28,7,index,'joint',.7,.35)
        b=P.sides(True,'full',28,7,index,'joint',.7,.35)
        m,n=len(a.ids),len(b.ids)
        pa=a.distance*P.tau**2;pb=b.distance*P.tau**2
        A,B,u,w=profile(a.residual,b.residual,P.J,P.mu,P.origin['y'],P.C,a.slack,b.slack)
        u=u-(P.origin['y']@P.slack/P.rho)**2
        meter.algebra('pairs',m*n)
        x,I,J,_=L.nearest(A,B,m*n,pa,pb)
        warm=x+u[I]+w[J]
        parts=whiten(P.J,P.mu,P.rho,P.C,P.slack,P.origin['y'],a.residual,b.residual,a.slack,b.slack)
        meter.algebra('cone_passes',2*m*n*(STEPS+1))
        simple=device(accel,parts,I*n+J,x,refine=False)
        cone=device(accel,parts,I*n+J,x,refine=True)
        delta=float(np.min(cone[:,0]-warm))
        require(delta>-1.e-9,'initial price')
        tested=[];gold=[];skipped=0
        for t,(i,j) in enumerate(zip(I,J)):
            try:r=P.step(a.residual[i]+b.residual[j],a.slack[i]+b.slack[j])
            except (ValueError,np.linalg.LinAlgError):
                skipped+=1;continue
            tested.append(t);gold.append(r['value']+pa[i]+pb[j])
        require(len(gold)>0,'local QP')
        seq=[v[tested] for v in [x,warm,cone[:,0],simple[:,-1],cone[:,-1]]]
        stats=gap_stats(np.asarray(gold),seq,['free','anchor','ray','add','cone'])
        trials.append(dict(source=name,pairs=len(x),skipped=skipped,checked=len(gold),stats=stats,
                           lowest_warm_improvement=delta,rows=len(P.C),parameters=P.J.shape[1]))
    return trials,meter.export()

def paths():
    return dict(test=digest(__file__),kernel=digest(ROOT/'gpu_cone.cu'),script=digest(ROOT/'cone_fit.py'),
                input=digest(DATA/'DG32/subset.json'))

def trial(dest):
    from gpu_runtime import Receipt
    from gpu_score import Scalar
    from gpu_bundle import Accelerator
    from gpu_joint import lock_host
    require(os.environ.get('DG_GUARDED')=='1','use guard')
    start=Receipt(dest)
    acc=Accelerator(start,graph=True)
    score=Scalar(start)
    lock=lock_host()
    test=algebra(acc)
    trials,cost=fixtures(acc,score)
    start.sync()
    cuda=acc.export()
    require(cuda['rays']==cost['spent']['rays'] and cuda['derivative_rays']==cost['spent']['derivative_rays'],'qualification rays')
    save(dest/'bounds.json',dict(controls=trials,algebra=test,files=paths(),cuda=cuda,cost=cost,paraxial=lock))
    print(test['errors'],[v['checked']for v in trials])

def publish(where,dest):
    from gpu_post import compact
    rc=compact(where,dest)
    r=read(where/'bounds.json')
    require(rc['uuid']==r['cuda']['device'] and len(r['controls'])==4 and r['files']==paths(),'cone control')
    pairs=sum(t['pairs']for t in r['controls'])
    require(pairs==r['cuda']['counts']['glass_pairs']['designs'] and
        r['cuda']['counts']['cone_passes']['designs']==2*(r['algebra']['pairs']+pairs)*(STEPS+1),'dual charges')
    save(dest/'bounds.json',r)
    print('cone passes',r['cuda']['counts']['cone_passes']['designs'],'pairs',pairs,'errors',r['algebra']['errors'])

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--synthetic',action='store_true')
    p.add_argument('--publish',type=Path)
    a=p.parse_args()
    if a.synthetic:
        s=algebra()
        print(s['pairs'],s['errors'])
        save(a.dest/'algebra.json',s)
    elif a.publish:publish(a.dest,a.publish)
    else:trial(a.dest)

