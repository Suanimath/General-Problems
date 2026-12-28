"""Match the integer-lag overlap and normalization of the same sampled pupil.
Use the image of each valid point under (2*asin(y)/pi,2*abs(x)/sqrt(1-y^2)-1).
Left-right symmetry is exact for meridional fields.
"""
from polish import *
from precheck import precheck
from envelope import options
from pathlib import Path
from numpy.polynomial.legendre import leggauss,legvander


@lru_cache(None)
def quadrature(N,n,m):
    pts,mask=pixels(N)
    T=2*np.arcsin(pts[:,1])/np.pi
    X=2*abs(pts[:,0])/np.sqrt(1.-pts[:,1]**2)-1.
    a,b=leggauss(n)[0],leggauss(m)[0]
    P=legvander(a,n-1);Q=legvander(b,m-1)
    M=legvander(T,n-1).T@legvander(X,m-1)/len(T)
    weights=np.linalg.solve(Q.T,np.linalg.solve(P.T,M).T).T
    assert np.max(abs(P.T@weights@Q-M))<1.e-12
    u,v=np.meshgrid(a,b,indexing='ij')
    x=.5*(v+1.)*np.cos(u*np.pi/2);y=np.sin(u*np.pi/2)
    assert abs(weights.sum()-1.)<1.e-13
    return np.column_stack([x.ravel(),y.ravel()]),weights.ravel()


def energy(task,N=256,n=10,m=8):
    nodes,weights=quadrature(N,n,m)
    task.nodes=np.vstack([task.nodes[:5],nodes])
    task.energy_weights=weights


def validate(keys):
    os.environ['WIDE_DISCRETE']='256'
    out=[]
    for key in keys:
        task,x=prepare(key,.05,.003)
        ref=json.loads(Path('runs/auto_'+key+'_256.json').read_bytes())
        mt=np.array(ref['mtf'])[:,:,0]
        target=ref['score'][0]
        r,g,M=task.evaluate(x,8,10)
        print('reference',key,target,'coarse delta',loss(r)-target,np.max(abs(M.v-mt)))
        for n,m in ((5,6),(6,7),(8,10),(10,12),(12,14)):
            energy(task,256,12,9)
            r,g,M=task.evaluate(x,n,m)
            error=np.max(abs(M.v-mt))
            delta=loss(r)-target
            assert abs(loss(r)-np.mean((1.-M.v)**2))<1.e-13
            h=2*(r.v@r.j)/8
            if Path('runs/'+key+'_descent_256.json').is_file():
                val=json.loads(Path('runs/'+key+'_descent_256.json').read_bytes())
                dh=h[32]/(.05*ph(x,task.I,task.slot)[34])
                ds=h[33]*x[33]
                print('gradient vs exact rays',dh,val['sensor_mm']['gradient'],ds,val['scale']['gradient'])
            out.append(dict(key=key,n=n,m=m,estimated=loss(r),target=target,score_error=delta,mtf_error=error))
            print('order',n,m,'score delta',delta,'MTF max',error)
    Path('runs/moment_accuracy_'+keys[0]+'.json').write_text(json.dumps(out,indent=2)+'\n')


def fit(src,key,preset,ladder=None):
    os.environ['WIDE_DISCRETE']='256'
    gap,margin,stop,dist,E,F=options[preset]
    task,x=prepare(src,gap,margin)
    task.dlimit=dist
    task.stop_clearance=stop
    task.full_stop=not bool(int(os.getenv('SLOPED_SUPPORT','0')))
    task.cap_limit=float(os.getenv('CAP_LIMIT','.995'))
    task.hold_nominal=True
    x[33:]=E,F
    energy(task,256,12,9)
    if ladder is None:
        ladder=[(6,7,14),(8,10,18),(10,12,15)]
    for n,m,it in ladder:
        x=run(task,x,n,m,it,E-1e-8,F-1e-8,0)
    r,g,M=task.evaluate(x,n,m)
    save(key,x[:33],task.I,task.slot,E,F,predicted=loss(r),margin=float(g.v.min()),gap=gap)
    pre={k:float(v) for k,v in precheck(get(key,False),angles=np.arange(481)*.0625,nr=180).items()}
    data=report(key,256)
    val=data['score'][0]
    baseline=json.loads(Path('runs/auto_'+src+'_256.json').read_bytes())['score'][0]
    result=dict(key=key,src=src,preset=preset,reserve=list(options[preset]),range=ladder,
      discrete=True,flat_support=task.full_stop,cap_limit=task.cap_limit,slack=float(g.v.min()),checks=pre,prior=baseline,score_predicted=loss(r),estimate=val,
      T_min=float(np.min(data['absorption_only_transmission'])),T_mean=float(np.mean(data['absorption_only_transmission'])))
    Path('runs/'+key+'_moments.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('corrected',key,val,'gain',baseline-val,'margin',g.v.min(),'worst d',pre['max_d'],flush=True)
    return result


if __name__=='__main__':
    if sys.argv[1]=='validate':
        validate(sys.argv[2:])
    else:
        for pair in sys.argv[2:]:
            fit(*pair.split(':'),sys.argv[1])
