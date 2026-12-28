"""Paired comparison restricted to reoptimized endpoints that meet a stated
mechanical tolerance on the proxy grid. Keep the full unfiltered data on disk.
"""
from q4_validate import *
def rank_stats(pred,true,groups):
    doc={}
    for key,m in groups.items():
        rec={};Y=true[m]
        if len(Y)<3:continue
        for name,x in pred.items():
            z=x[m]
            s=compare(z,Y)
            s['best_gap_um']=s['top5_rms']-float(Y.min())
            rec[name]=s
        doc[key]=dict(n=len(Y),lowest=float(Y.min()),metrics=rec)
    return doc
def run(label,source='q4validate',tol='1.e-7'):
    tol=float(tol);raw=dict(np.load('models/'+source+'.npz'))
    u=dict(np.load('models/q4curv.npz'));a=dict(np.load('models/q4loc11.npz'));d=read('models/q4loc11.json')
    I=raw['I'];X=raw['x'];U=(h[I]-h[a['i']]).reshape(-1,18)
    v=terms(u,U)
    fixed=v[:,:3].sum(1);switch=shapes(a,I)[0]
    quartic=v[:,[0,1,2,4,5]].sum(1)
    pred=dict(fixed=fixed,switch=switch,cubic=fixed+v[:,3],residual=quartic,corrected=quartic+switch-fixed,
            cubic_plus_quartic=quartic+v[:,3]-v[:,5])
    F=CPU(d,14)
    train=stages(d,((6,4.,36),(7,25.,50),(13,120.,66),(14,2800.,45)))
    repair=stages(d,((13,21.,35),(13,340.,54),(14,2900.,35),(14,13500.,28)))
    tic=time.monotonic();Y=[];S=[];out=[];modes=[]
    for j,(x,i)in enumerate(zip(X,I)):
        if source!='q4validate':
            x=a['x'].copy();x[25:]=h[i].ravel()
            x,_=chain(x,train)
        y,w=F(x,1,5)
        if w[0].min()<-tol:
            start=0 if w[0].min()<-2e-4 else 2
            x,_=chain(x,repair[start:],damping=1.e-5)
            y,w=F(x,1,5)
        Y.append(np.linalg.norm(y[0]));S.append(w[0].min())
        modes.append(np.array_equal(np.where(w[0]<1.e-6)[0],a['act']))
        out.append(x)
        if j%20==19:print(j+1,time.monotonic()-tic,'within tolerance',int(sum(np.array(S)>=-tol)),flush=True)
    Y=np.array(Y);S=np.array(S);modes=np.array(modes);good=S>=-tol
    tab=dict(good=good,all=np.ones(len(Y),dtype=bool))
    if source=='q4validate':
        for j,key in enumerate(('rear','anomaly','chord')):
            tab[key]=good&(np.arange(len(Y))//(len(Y)//3)==j)
    else:
        tab['changed']=good&(np.sum(I!=a['i'],axis=1)>=2)
    stats=rank_stats(pred,Y,tab)
    for group,z in stats.items():
        print(group,z['n'],z['lowest'])
        for key,row in z['metrics'].items():
            print(key,round(row['median_abs_error_um'],7),round(row['rho'],4))
    doc=dict(source=source,hash=sha('models/'+source+'.npz'),elapsed=time.monotonic()-tic,stats=stats,
        same_active=int(modes[good].sum()),tol=tol,excluded=int(sum(~good)),total=len(I))
    save('runs/'+label+'.json',doc)
    np.savez_compressed('models/'+label+'.npz',I=I,x=out,r=Y,g=S,unchanged=modes,keep=good,**pred)
if __name__=='__main__':run(*sys.argv[1:])
