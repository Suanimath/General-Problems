"""LD01p. Fixed, pre-existing perturbations only. No design optimization."""
from check_ranking import *
import section_fit as sf
import split_rays as sr
from check_half import family
from argparse import ArgumentParser
REGIMES=[('same',1),('same',3),('same',5),('plus',3),('plus',5),('qr',3),('qr',5)]

def field_delta(val):
    h=val.reshape(3,len(XY),2,-1)
    return h[:,1:]-h[:,:1]
def measure(Y,Y0,M):
    v=sf.predict(Y,Y0,*M)
    return field_delta(v)
def one(key,v,idx,guard,regimes=REGIMES,probes=None):
    z,g=point(v);a,b=half(z),half(z,True)
    ref=read(DATA/'LD01g'/f'{key}.json')
    rng=np.random.default_rng(ref['seed'])
    size=len(ref['left']['ids'])
    left,A,E=variants(a,b,g[:3],z[18],size,False,rng)
    right,B,G=variants(a,b,g[5:2:-1],z[18],size,True,rng)
    for name,x in [('left',left),('right',right)]:
        require((x['ids']==ref[name]['ids']).all(),'fixed inputs')
    q0=join(A,b,z[18]);q1=join(a,B,z[18])
    before=packet(z)
    models={};details={}
    for line in range(3):
        U,D=sf.changes(z,q1,line,X)
        base=field_delta(D).transpose(3,0,1,2)
        require(np.max(abs(base-G[:,line]+before[line]))<1.e-9,'one-side displacement')
        V=np.stack([sr.left(q,X,line)@sf.pupil_map(z,line).T for q in q0])
        extra={}
        for label,k in regimes:
            cache=(label if probes else 'qr',k)
            if label!='same' and cache not in extra:
                cal=probes(label,k) if probes else sf.probes(k)
                extra[cache]=sf.changes(z,q1,line,sf.design(cal))
            if label=='same':p,q=U,D
            elif label=='plus':
                p=np.concatenate([U,extra[cache][0]])
                q=np.concatenate([D,extra[cache][1]])
            else:p,q=extra[cache]
            W,stats=sf.fit(p,q,k)
            name=label+str(k)
            if name not in models:models[name]=[];details[name]=[]
            models[name].append((U,V,W,k))
            details[name].append(stats)
            guard.tick(0,1)
    names=list(models)
    valid=np.array(ref['valid']);actual=np.array(ref['exact'])
    err=np.zeros((size,size,len(names)));est=err.copy()
    for i in range(size):
        exact=[]
        for j in range(size):
            if valid[i,j]:
                f=packet(join(A[i],B[j],z[18]))
                require(abs(actual[i,j]-rms(f))<1.e-9,'changed LD01g target')
                exact.append(f)
            else:exact.append(np.zeros_like(before))
        baseline=E[i]+G-before
        for k,name in enumerate(names):
            diff=np.stack([measure(V[i],U,(W,t)) for U,V,W,t in models[name]])
            y=baseline+np.moveaxis(diff,-1,0)
            est[i,:,k]=rms(y)
            err[i,:,k]=rms(y-np.asarray(exact))
        guard.tick(0,1)
    return dict(names=names,information=details,estimate=est,valid=valid,errors=err,
              ranking=[quality(est[:,:,k],actual,valid)for k in range(len(names))])

def aggregate(rows):
    values=[];base=[];metrics=[];conditioning=[]
    names=next(iter(rows.values()))['names']
    for key,v in rows.items():
        old=read(DATA/'LD01g'/f'{key}.json')
        jac=read(DATA/'LD01o'/f'{key}.json')['audit']
        ok=np.asarray(v['valid'])
        base.append(np.stack([np.asarray(old['discrepancy'])[...,0],jac['vector_error']],axis=-1)[ok])
        values.append(np.asarray(v['errors'])[ok])
        metrics.append(v['ranking'])
        conditioning.append([[r['condition']for r in v['information'][k]]for k in names])
    Y=1000.*np.concatenate(values);ref=1000.*np.concatenate(base)
    record=dict(models=names,rays=[len(sf.probes(i)) for i in [3,5]],
                n=len(Y),median=np.median(Y,axis=0),p90=np.quantile(Y,.90,axis=0),
                p99=np.quantile(Y,.99,axis=0),worst=np.max(Y,axis=0),
                fraction_better_than_additive=np.mean(Y<ref[:,0:1],axis=0),
                fraction_better_than_tangent=np.mean(Y<ref[:,1:2],axis=0),
                largest_condition=np.max(conditioning,axis=(0,2)))
    for k in ['rho','best_rank','recall4','log_mae']:
        record[k]=np.mean([[q[k] for q in v] for v in metrics],axis=0)
    return record

def main():
    ap=ArgumentParser();ap.add_argument('--limit',type=int,default=16);opt=ap.parse_args()
    root=DATA/'LD01p';guard=Guard(root)
    data={}
    for idx,(key,v) in enumerate(read(DATA/'DG32/subset.json').items()):
        if idx>=opt.limit:break
        path=root/(key+'.json')
        if not path.exists():
            s=process_time();t=perf_counter()
            q=one(key,v,idx,guard)
            save(path,dict(**q,cpu=process_time()-s,wall=perf_counter()-t))
        data[key]=read(path)
        print(idx,key,flush=True)
        guard.tick(idx+1,16)
    t=aggregate(data)
    if len(data)==16:save(root/'summary.json',t)
    for k,v in t.items():print(k,v)
if __name__=='__main__':main()

