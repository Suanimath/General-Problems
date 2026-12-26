"""Device and numeric qualification on immutable, non-held-out development inputs.
Existing CPU artifacts are used only as differential controls. No training here.
"""
from base_dg import *
from gpu_bundle import Accelerator,DeviceSearch,cp
from gpu_runtime import Receipt
from search_cost import Meter,nominal,Mechanical,point
from gpu_score import Scalar
import sys,json,math

def run(root):
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    r=Receipt(root)
    a=Accelerator(r,graph=True)
    lim=dict(calls=10**7,gradients=10000,wall_cap=36000,cpu_cap=36000)
    cuts=Meter(lim)
    L=DeviceSearch(a,cuts)
    data=read(DATA/'DG32/subset.json')
    X=np.array([point(x)[0] for x in data.values()])
    require(X.shape==(16,37),'test set changed')
    # Include expected optical failures in the same packets.
    Y=X[:4].copy()
    Y[:,0]=[23.,-24.,25.,-25.]
    X=np.vstack([X,Y])
    diffs={};errors=[];costs=[]
    def check(label,x,y,tol=1e-8):
        require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),label+' shapes')
        d=float(np.max(np.abs(x-y),initial=0.))
        s=float(np.max(np.abs(x-y)/np.maximum(1.,np.abs(y)),initial=0.))
        old=diffs.get(label,[0.,0.])
        diffs[label]=[max(d,old[0]),max(s,old[1])]
        require(s<tol,f'{label} abs={d} scaled={s}')
    for ix,key in enumerate(['4a','5c','7b']):
        L.beta=[0.,.07,.032][ix];L.lat=[0.,.42,.6][ix]
        L.shop=[None,(1.2,.55,.032),(1.6,.65,.0178)][ix]
        L.real_stop=ix==2
        device=L.packet(key,9 if ix==2 else 5,0,1.)
        control=Mechanical(L,device.e,0,1.)
        for grad,probe in [(False,False),(True,False),(False,True),(True,True)]:
            before=L.stop_bill.copy()
            bad,y,h,g,v=device.work_many(X,grad,True,probe)
            after=L.stop_bill.copy()
            ne=0
            for i,z in enumerate(X):
                try:yr,hr,gr,vr=control.work(z,grad,True,probe)
                except ArithmeticError:
                    require(bad[i]>0,f'{ix} missed invalid ray {i}')
                    ne+=1
                    continue
                require(bad[i]==0,f'{ix} GPU {bad[i]} on supported case {i}')
                for label,aa,bb in [('y',y[i],yr),('constraints',h[i],hr),('derivative',g[i],gr),('small',v[i],vr)]:
                    check(label,aa,bb)
            require(ne>=1 and ne<12,'stress test coverage')
            errors.append(dict(rule=key,grad=grad,probe=probe,invalid=ne,attempted=len(X)))
            costs.append(dict(gpu={k:after[k]-before[k] for k in after},
                              control={k:L.stop_bill[k]-after[k] for k in after}))
            L.stop_bill=after
            # Capture, reuse on another input, hit a failure, then recover.
            for i in [0,6,16,1]:
                b2,y2,h2,g2,v2=device.work_many(X[i:i+1],grad,True,probe)
                require(bool(bad[i])==bool(b2[0]),'graph mask')
                if b2[0]:continue
                for label,aa,bb in [('y',y2,y),('constraints',h2,h),('derivative',g2,g),('small',v2,v)]:
                    check('graph_'+label,aa[0],bb[i],1e-13)
            if not probe:
                y2,h2,g2,v2=device.work(X[0],grad,False,False)
                require(v2 is None,'no pencil requested')
                check('graph_no_pencil',y2,y[0],1e-13)
            print(key,grad,probe,ne,max(d[1] for d in diffs.values()),flush=True)

    for i,z in enumerate(X[:16]):
        grad=i%4==0
        est=L.nominal(z,grad,profile=True)
        cpu=nominal.model(z,grad)
        if not grad:
            # The legacy C++ ABI leaves 25 scratch columns after the value
            # in its fixed-width info record. They are not derivatives.
            require(cpu['clearance'].shape==(11,26),'C++ ABI')
            cpu['clearance']=cpu['clearance'][:,:1]
        for k in ['u','f','h','efl','bfl','value','min_forward','clearance']:
            check('nominal_'+k,np.asarray(est[k]),np.asarray(cpu[k]))
        if grad:
            d=est['u'][:,19]
            b=est['u'][:,0]
            check('sensor_jac',est['quadratics'][0],np.array([d@d,d@b,b@b]),1.e-11)
        from focus_envelope import evaluate
        moved=z.copy()
        dt=(-1.)**i*(.01+i*.0015)
        moved[18]+=dt
        more=L.nominal(moved,False,profile=True)
        check('plane_shift',evaluate(dt,est['quadratics']),more['quadratics'][:,2],1.e-11)
        check('chief_shift',est['chief']+dt*est['slopes'],more['chief'],1.e-12)
        check('last_step',np.array([est['last_forward']+dt]),np.array([more['last_forward']]),1.e-12)
    rng=np.random.default_rng(20260415)
    pairs=[]
    for m,n,d in [(3,2,9),(13,41,38),(107,107,253),(64,77,512)]:
        A,B=rng.normal(size=(m,d)),rng.normal(size=(n,d))
        pa,pb=rng.random(m),rng.random(n)
        # One near-cancelling pair plus an exact tie at a different ID.
        B[0]=-A[0]+1e-10
        A[-1]=A[0];pa[-1]=pa[0]
        K=min(m*n,33)
        cuts.algebra('pair_metric',m*n)
        values,i,j,stat=L.nearest(A,B,K,pa,pb)
        ref=(((A[:,None,:]+B)**2).sum(-1)+pa[:,None]+pb).ravel()
        best=np.argsort(ref,kind='stable')[:K]
        require(np.array_equal(i*n+j,best),'pair index or tie')
        check('pair',values,ref[best],1e-12)
        pairs.append(dict(shape=[m,n,d],k=K,stat=stat))
    require(a.rays==cuts.count['rays'] and a.jrays==cuts.count['derivative_rays'],'meter and CUDA counts')
    save(root/'kernel.json',dict(diffs=diffs,tests=errors,costs=costs,pairs=pairs,meter=cuts.export(),cuda=a.export()))
    s=Scalar(r)
    cases={**data,'template':read(DATA/'DG00/original_0.json'),'template_free':read(DATA/'DG00/original_1.json')}
    rows={}
    for name,x in cases.items():
        v=s(x)
        require(abs(v['delta'])<1.e-10,'scalar replay')
        require(np.max(np.abs(v['iors'][[1,3,4,7,8,10]]-catalog()[0][x['ids']]))<1e-12,'indices')
        if 'terms' in x:
            check('six',np.array(list(v['terms'].values())),np.array(list(x['terms'].values())))
        rows[name]=v
        if name=='template':
            print('template',v['F'],v['terms'],flush=True)
    r.sync()
    save(root/'scores.json',dict(rows=rows,max_error=max(abs(v['delta']) for v in rows.values()),diffs=diffs))
    print('qualified',len(rows),'max relative-or-absolute',max(d[1] for d in diffs.values()),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))

