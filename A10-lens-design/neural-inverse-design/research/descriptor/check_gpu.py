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
    a=Accelerator(r)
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
            print(key,grad,probe,ne,max(d[1] for d in diffs.values()),flush=True)

    for i,z in enumerate(X[:16]):
        grad=i%4==0
        est=L.nominal(z,grad)
        cpu=nominal.model(z,grad)
        for k in ['u','f','h','efl','bfl','value','min_forward','clearance']:
            check('nominal_'+k,np.asarray(est[k]),np.asarray(cpu[k]))
    require(a.rays==cuts.count['rays'] and a.jrays==cuts.count['derivative_rays'],'meter and CUDA counts')
    save(root/'kernel.json',dict(diffs=diffs,tests=errors,costs=costs,meter=cuts.export(),cuda=a.export()))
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

