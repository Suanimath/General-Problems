"""Prediction benchmark for the nonlinear reduced-response tensor.
Sampling uses catalogue coordinates alone and never model predictions.
"""
from q4_beam import *
from scipy.stats import spearmanr
def samples(anchor,n,seed):
    base=anchor['i'].copy();rng=np.random.default_rng(seed)
    # One anomalous glass transfer plus a fixed-power perturbation of two
    # rear slots. A third cohort follows nearby glasses to the adverse chord.
    key=np.load('models/q4pv3.npz')['I'][0]
    def pick(j,ref,rad):
        d=np.linalg.norm(h[catalogue]-h[ref],axis=1)
        idx=np.where((d<=rad)&(d>1e-9)&(catalogue!=base[j]))[0]
        return rng.choice(catalogue[idx])
    groups=[];seen=known()
    for kind in ('rear','anomaly','chord'):
        cohort=[];attempts=0
        while len(cohort)<n:
            i=base.copy();attempts+=1
            if attempts>20000:raise RuntimeError('insufficient unused spectra')
            if kind=='rear':
                for j in rng.choice(np.arange(2,6),3,replace=False):i[j]=pick(j,base[j],.18)
            elif kind=='anomaly':
                m=rng.integers(2)
                i[m]=pick(m,base[m],.36)
                for j in rng.choice(np.arange(2,6),2,replace=False):i[j]=pick(j,base[j],.18)
            else:
                for j in [0,1,4]:i[j]=pick(j,key[j],.07)
            if tuple(i)in seen:continue
            seen.add(tuple(i));cohort.append(i)
        groups.extend(cohort)
    return np.array(groups)
def compare(pred,true):
    delta=np.abs(pred-true**2)
    signed_root=np.sign(pred)*np.sqrt(abs(pred))
    j=pred.argsort()[:5]
    return dict(mean_abs_error_sq=float(delta.mean()),median_abs_error_um=float(np.median(abs(signed_root-true))),
        rho=float(spearmanr(pred,true).statistic),top5_rms=float(true[j].min()))
def run(label='q4validate',n='40',seed='612042'):
    n,seed=int(n),int(seed)
    u=dict(np.load('models/q4curv.npz'));a=dict(np.load('models/q4loc11.npz'))
    d=read('models/q4loc11.json')
    I=samples(a,n,seed)
    U=(h[I]-h[a['i']]).reshape(len(I),18)
    v=terms(u,U)
    fixed=v[:,:3].sum(1);switch=shapes(a,I)[0]
    quartic=v[:,[0,1,2,4,5]].sum(1)
    models=dict(fixed=fixed,switch=switch,cubic=fixed+v[:,3],residual=quartic,corrected=quartic+switch-fixed,
                cubic_plus_quartic=quartic+v[:,3]-v[:,5])
    paths=stages(d,((4,.85,36),(7,14.,50),(13,200.,64),(14,1400.,34)))
    X=[];Y=[];S=[];modes=[]
    t=time.monotonic()
    for j,i in enumerate(I):
        x=a['x'].copy();x[25:]=h[i].ravel()
        y,c=chain(x,paths,damping=4.e-4)
        z=paths[-1][0](y,1,5)
        if z is None:raise RuntimeError('invalid ray on holdout')
        X.append(y);Y.append(np.linalg.norm(z[0][0]));S.append(z[1][0].min())
        modes.append(np.array_equal(np.where(z[1][0]<1.e-6)[0],a['act']))
        if j%30==29:print('progress',j+1,time.monotonic()-t,flush=True)
    Y=np.array(Y);S=np.array(S);modes=np.array(modes)
    np.savez_compressed('models/'+label+'.npz',I=I,x=X,r=Y,g=S,unchanged=modes,**models)
    doc=dict(n=n,seed=seed,elapsed=time.monotonic()-t,cohorts={})
    for j,cohort in enumerate(('rear','anomaly','chord','all')):
        sl=slice(j*n,(j+1)*n)if j<3 else slice(None)
        stats={key:compare(v[sl],Y[sl])for key,v in models.items()}
        rec=dict(metrics=stats,count=len(Y[sl]),same_active=int(modes[sl].sum()),best=float(Y[sl].min()),slack=float(S[sl].min()))
        doc['cohorts'][cohort]=rec
        print(cohort,rec['same_active'],rec['best'],rec['slack'])
        for key,val in stats.items():print(key,round(val['median_abs_error_um'],6),round(val['rho'],4))
    save('runs/'+label+'.json',doc)
if __name__=='__main__':run(*sys.argv[1:])
