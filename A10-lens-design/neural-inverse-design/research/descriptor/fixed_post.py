"""A conditional post-optimization ablation from each frozen BIPOP result.

Fix all descriptor entries and eight gaps. No call to the outer loop and
no access to the archived outcome except the number of gradient calls.
"""
from nominal import *
from quality_dg import point
from argparse import ArgumentParser
import quadprog

def geometry(z,variable,lo,hi):
    return bool(np.all(np.isfinite(z)) and np.all(z[variable]>=lo-1.e-10) and np.all(z[variable]<=hi+1.e-10))

def setting(z,ray,variable,lo,hi,force=True):
    """Select an EFL pivot with slack. The sensor coordinate is an increment
    of defocus relative to the current Gaussian back focal length.
    """
    ef=ray['f'][0];q=ray['f'][1:];b=np.zeros(37);b[:25]=ray['dB']
    margin=np.minimum(z[variable]-lo,hi-z[variable])
    v=np.abs(q[variable])*(.00001+np.minimum(margin,.3))
    v[variable>=10]=0.
    pivot=variable[np.argmax(v)]
    stable=force and abs(ef)<.03 and abs(q[pivot])>1.e-5 and max(v)>1.e-5
    use=variable[variable!=pivot] if stable else variable
    A=EYE[use].T.copy();u=np.zeros(37)
    if stable:
        A[pivot]=-q[use]/q[pivot]
        u[pivot]=-ef/q[pivot]
        A[18]+=b@A;u[18]+=b@u
    if not stable:pivot=None
    def decode(step):
        t=z+A@step+u
        t[variable]=np.clip(t[variable],lo,hi)
        if pivot is not None:
            t,_=focus(t,ray['efl']-ef,z[18]-ray['bfl']+step[-1],False,pivot)
        require(geometry(t,variable,lo,hi),'retracted step left the box')
        t[variable]=np.clip(t[variable],lo,hi)
        return t
    return A,u,use,decode,pivot

def solve_step(Q,g,slopes,slacks,T,low,high,damping,units):
    n=len(g);m=len(slacks);d=n+m
    H=np.eye(d)
    H[:n,:n]=Q
    H.flat[:n*(d+1):d+1]+=damping*damping/(units*units)
    q=np.zeros(d);q[:n]=-g
    A=np.zeros((d,2*len(low)+m))
    A[:n,:len(low)]=T.T
    A[:n,len(low):2*len(low)]=-T.T
    A[:n,-m:]=slopes.T
    A[n:,-m:]=np.eye(m)
    t=quadprog.solve_qp(H,q,A,np.r_[low,-high,-slacks])[0]
    return t[:n]

def problem(z,s,variables,bounds,force=True):
    lo,hi=bounds
    A,u,use,decode,pv=setting(z,s,variables,lo,hi,force)
    y=np.vstack([s['u'],s['f']])
    y0=y[:,0]+y[:,1:]@u
    D=y[:,1:]@A
    B=s['h'][:,1:]@A
    slack=s['h'][:,0]+s['h'][:,1:]@u
    # Drop only inactive axis constraints that are constant in the current chart.
    ix=(np.max(abs(B),axis=1)>1.e-14)|(slack<0.)
    B,slack=B[ix],slack[ix]
    norms=np.where(use<10,1.,np.where(use==18,1.,4.))
    x=(z+u)[variables]
    low=np.maximum(lo-x,np.where(variables<10,-.6,-5.))
    high=np.minimum(hi-x,np.where(variables<10,.6,5.))
    H=D.T@D;g=D.T@y0
    def step(mu):
        inc=solve_step(H,g,B,slack,A[variables],low,high,mu,norms)
        r=y0+D@inc;v=np.minimum(slack+B@inc,0.)
        predicted=s['value']-(r@r+v@v)
        return decode(inc),predicted
    return step,pv

def fixed(v,maxgrad,guard=None,mu=.001):
    """At most maxgrad raw Jacobians and 2*maxgrad scalar evaluations,
    excluding the two original score calls reserved for selection/replay.
    """
    start=process_time();t=perf_counter()
    require(not v['free'] and v['f']==CODE_F,'upstream BIPOP start')
    z,g=point(v)
    x0=z.copy()
    ids=np.r_[0:10,18];sign=np.sign(z[:10])
    low=np.r_[np.where(sign>0.,.1,-25.),-np.inf];high=np.r_[np.where(sign>0.,25.,-.1),np.inf]
    budget=int(maxgrad)
    history=[];nj=0;nf=0;nstep=0
    value=float(v['F']);initial=None
    status='limit'
    for k in range(budget):
        if nf>=2*budget:break
        if guard:guard.tick(0,1)
        try:
            nj+=1
            s=model(z,True)
            value=s['value']
            if initial is None:initial=value
            move,pv=problem(z,s,ids,(low,high))
        except ArithmeticError as ex:
            status='trace '+str(ex);break
        accepted=False
        for j in range(12):
            if nf>=2*budget:break
            nstep+=1
            try:
                trial,improve=move(mu)
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):
                if pv is not None and j==1:move,pv=problem(z,s,ids,(low,high),False)
                mu*=3.
                continue
            if improve<max(1.e-16,1.e-12*value):
                status='stationary';break
            nf+=1
            try:after=model(trial,False)['value']
            except ArithmeticError:after=None
            ratio=(value-after)/improve if after is not None else -1.
            history.append([nj,nf,mu,value,improve,after,pv,ratio])
            if ratio>.0001:
                z=trial;value=after;accepted=True
                if ratio>.8:mu=max(1.e-7,mu*.45)
                if ratio<.25:mu*=1.7
                break
            mu*=3.
        if not accepted:
            if status=='limit'and nf<2*budget:status='no step'
            break
    # Avoid moving untouched boundary radii by one ulp on round-tripping.
    q=unpack(z,True)
    unchanged=z[:10]==x0[:10]
    q[:10][unchanged]=np.array(v['q'])[:10][unchanged]
    require(geometry(z,ids,low,high) and inside(q,2.e-8) and np.array_equal(x0[10:18],z[10:18]) and
            np.array_equal(np.sign(z[:10]),sign),'changed descriptor')
    if initial is None:
        # No ray was usable. Return the starting prescription in the author's
        # converted sensor convention, without accepting an incomplete score.
        value=float(v['F'])+max(0.,.1-z[18])**2
    result=dict(q=q,ids=g,F=value,free=True,f=CODE_F)
    return dict(design=result,status=status,charged=dict(gradient_cap=budget,gradient=nj,values=nf,
             selection=2,gradient_rays=nj*COST,value_rays=nf*COST+2*6396,steps=nstep),
             first=initial,history=history,cpu=process_time()-start,wall=perf_counter()-t)

def run(root,src):
    guard=Guard(root);obj=read(src/'records.json')
    require(int(obj['summary']['max_evals'])==25000000 and obj['usage']['status']==0,'complete run required')
    co={};rows=[r for r in obj['records'] if r['generation']==0]
    require(len(rows)==25,'common first generation')
    for k,r in enumerate(rows):
        v=r['before'];name='post_'+str(r['index'])
        budget=r['post_optimization_gradient_evaluations_used']
        path=root/(name+'.json')
        if not path.exists():
            d=fixed(v,budget,guard)
            save(path,dict(input=v,seed=obj['summary']['seed'],**d))
        q=read(path)
        require(q['input']==v and q['charged']['gradient_cap']==budget,'stale record')
        co[name]=q['design']
        guard.tick(k+1,len(rows))
    save(root/'candidates.json',co)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('name');p.add_argument('origin')
    opt=p.parse_args();run(DATA/opt.name,DATA/opt.origin)

