"""Post-hoc audit of all submitted designs, without changing either F champion.

Nominal and physical pupils are the same as in gpu_verify. Failed designs
remain failures, even if other wavelengths or fields traced successfully.
"""
from gpu_verify import *
from gpu_compare import optical_descriptor,describe
from gpu_panel import locate_case
from gpu_runtime import digest
from collections import Counter
import jax,math

def catalogue(pair):
    q=read(pair/'paired.json')
    a,b,c=locate_case(q)
    original={str(t['index']):t['after'] for t in read(a/'records.json')['records']}
    joint={str(t['index']):t['after'] for t in read(b/'first.json')['first']}
    require(all(original[k]==v for k,v in joint.items()),'paid common prefix')
    for key,v in read(c/'candidates.json').items():
        e=read(c/'author'/(key+'.json'))
        require(all(e[k]==v[k]for k in ['q','ids','f','free']),'submitted scalar')
        joint[key]=dict(v,F=e['F'])
    threshold=read(a/'records.json')['meta']['baseline_loss']
    byname={}
    records={}
    for label,source in (('original',original),('joint',joint)):
        require(describe(list(source.values()),threshold)==q['diversity'][label],'archive counts')
        keys=[]
        for key,v in source.items():
            actual=('shared_' if key.isdigit() and int(key)<=25 else label+'_')+key
            if actual in records:require(records[actual]==v,'input change')
            records[actual]=v
            keys.append(actual)
        byname[label]=keys
    return records,byname,threshold,q

def native(score,items):
    """One separate GPU computation of the author's six terms for each input."""
    out={}
    for above in (False,True):
        keys=[k for k,v in items.items()if v['free']==above]
        if not keys:continue
        _,full=score.setup(above)
        compute=jax.jit(jax.vmap(full))
        for i in range(0,len(keys),256):
            part=keys[i:i+256]
            x=np.asarray([items[k]['q'] for k in part],np.float64)
            g=np.asarray([items[k]['ids'] for k in part],np.float64)
            y,*extra=compute(x,g)
            score.rc.check('census_'+str(int(above)),y,len(part))
            values=np.asarray(y)
            require(values.shape==(len(part),6) and np.isfinite(values).all(),'batch full terms')
            for j,k in enumerate(part):
                v=items[k]
                F0=v['F'];F1=float(values[j].sum())
                out[k]=dict(F=F0,replay=F1,scaled_delta=abs(F1-F0)/max(1.,abs(F0)),
                    six=dict(zip(CNAMES,values[j])),inside=inside(x[j],1.e-9),dropped=values[j,1])
    require(set(out)==set(items),'all items')
    return out

def aperture(actual):
    nh,nr,nt=(21,14,48) if actual else (41,18,72)
    pos,w=disk(nr,nt)
    t=np.arange(112)*(2.*np.pi/112.)if actual else np.arange(nt+1)*(np.pi/nt)
    xy=np.vstack([pos,[0.,0.],np.c_[np.sin(t),np.cos(t)]])
    return field_grid(nh),xy,w

class Audit:
    def __init__(self):
        source=source_text()+'\n'+(ROOT/'gpu_archive.cu').read_text()
        self.sha=hashlib.sha256(source.encode()).hexdigest()
        self.mod=cp.RawModule(code=source,options=('--std=c++17','--prec-div=true','--prec-sqrt=true'))
        self.ledger=[]
    def call(self,name,n,*args):
        k=self.mod.get_function(name)
        k(((n+127)//128,),(128,),tuple(np.int32(x)if isinstance(x,int)else x for x in args))
    def batch(self,designs,actual):
        start=time.perf_counter()
        fields,xy,w=aperture(actual)
        proj={}
        out={}
        for key,v in designs.items():
            try:proj[key]=vectors(v,fields)
            except (ArithmeticError,FloatingPointError,ZeroDivisionError)as err:out[key]=dict(issue=str(err))
        if not proj:return out
        keys=list(proj)
        B=len(proj);nf=len(fields);N=len(xy);n=len(w);Q=B*nf*3*N
        require(Q<2**27 and n<N and B<=24,'bounded address space')
        arrays=np.stack([proj[k][0] for k in keys])
        u=cp.asarray(arrays,order='C');p=cp.asarray(xy,order='C')
        a=cp.zeros((B,nf,3,N,5),dtype=cp.float64)
        h=cp.zeros((B,nf,3,N,11),dtype=cp.float64)
        R=cp.zeros(B,dtype=cp.float64)
        rc=cp.zeros(B,dtype=cp.int32)
        first=cp.cuda.Event();last=cp.cuda.Event()
        first.record()
        self.call('arch_reference',B,u,B,3*nf,R,rc)
        self.call('arch_grid',Q,u,B,3*nf,p,N,int(actual),R,a,h,rc)
        weights=a[:,:,:,:n,2]*cp.asarray(w)
        X=a[:,:,:,:n,:2]
        flux=cp.sum(weights,axis=(2,3))
        center=cp.sum(X*weights[...,None],axis=(2,3))/cp.maximum(flux[...,None],1.e-50)
        errors=X-center[:,:,None,None,:]
        rms=cp.sqrt(cp.sum(errors**2*weights[...,None],axis=(2,3,4))/cp.maximum(flux,1.e-50))*1.e3
        high=cp.max(h,axis=(1,2,3))
        advance=cp.min(a[...,3],axis=(1,2,3))
        trials=cp.sum(a[...,4])
        require(all(x.device.id==0 and x.dtype==cp.float64 for x in
            [u,p,a,h,R,weights,X,flux,center,errors,rms,high,advance,trials]),'archive audit on FP64 CUDA')
        last.record();last.synchronize()
        res=rc.get();m=rms.get();H=high.get();fd=advance.get();flux=flux.get()
        self.ledger.append(dict(designs=B,fields=nf,pupil=N,requests=Q,physical_stop=actual,
            failed=int((res!=0).sum()),aim_iterations=int(trials),stop_references=B+int(actual)*Q,
            cuda_id=0,dtype='float64',event_ms=cp.cuda.get_elapsed_time(first,last),wall=time.perf_counter()-start))
        for i,k in enumerate(keys):
            if res[i]:
                out[k]=dict(issue='independent CUDA ray failure '+str(int(res[i])))
                continue
            try:
                require(np.isfinite(m[i]).all() and np.isfinite(H[i]).all() and np.isfinite(flux[i]).all() and
                  min(flux[i])>0. and np.isfinite(fd[i]),'finite audit')
                _,c,d,*_=proj[k]
                geom=summaries(c,d,H[i])
                good=bool(geom['min_gap']>0. and geom['common_gap'] is not None and geom['common_gap']>0. and fd[i]>0.)
                out[k]=dict(h_max=H[i],poly_um=m[i],max_poly_um=max(m[i]),avg_poly_um=float(np.sqrt(np.mean(m[i]**2))),
                  min_forward=fd[i],min_gap=geom['min_gap'],common_gap=geom['common_gap'],valid_geometry=good,
                  projected_flux=float(np.min(flux[i]*np.cos(np.deg2rad(fields))/flux[i,0])))
            except ArithmeticError as ex:out[k]=dict(issue=str(ex))
        return out

def match(row,record):
    gaps={}
    require(abs(row['F']-record['F'])<1.e-10*max(1.,record['F']),'same F')
    for key in ('grid41','real21'):
        x=row[key];y=record[key]
        if 'issue'in y or 'issue'in x:
            require('issue'in x and 'issue'in y,'inconsistent audit status')
            continue
        for k in ('h_max','poly_um','max_poly_um','avg_poly_um','common_gap','min_forward','min_gap'):
            a=x[k];b=y[k]
            if a is None or b is None:require(a is None and b is None,'missing dimension')
            else:gaps[key+'_'+k]=np.max(np.abs(np.array(a)-b))
    require(max(gaps.values(),default=0.)<1.e-7,'archive vs champion audit')
    return gaps

def aggregate(items,stats,keys,threshold):
    best=min(keys,key=lambda k:stats[k]['F'])
    sorted_ids=sorted(keys,key=lambda k:stats[k]['F'])
    groups={}
    for key in sorted_ids:
        sig=optical_descriptor(items[key],True)
        if sig not in groups:groups[sig]=key
    selected=list(groups.values())
    def slice_rows(names):
        v=[k for k in names if stats[k]['nominal_valid']]
        a=[k for k in v if stats[k]['both_valid']]
        def report(L,mode):
            if not L:return dict(count=0)
            t=min(L,key=lambda k:stats[k][mode]['max_poly_um'])
            q=min(L,key=lambda k:stats[k]['F'])
            return dict(count=len(L),min_worst_RMS=[t,stats[t][mode]['max_poly_um'],stats[t]['F']],
               min_F=[q,stats[q]['F'],stats[q][mode]['max_poly_um']],
               below_template=sum(stats[k]['F']<threshold for k in L))
        return dict(n=len(names),nominal=report(v,'grid41'),nominal_and_mechanical=report(a,'real21'),
                    nominal_failed=sum('issue'in stats[k]['grid41']for k in names),
                    stop_failed=sum('issue'in stats[k]['real21']for k in names))
    return dict(winner=best,F=stats[best]['F'],all_offers=slice_rows(keys),unique_by_F_then_ior=slice_rows(selected))

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--pair',type=Path)
    src.add_argument('--fixture',type=Path)
    a=parser.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','guard')
    rc=Receipt(a.root);score=Scalar(rc)
    if a.fixture:
        items=read(a.fixture)
        groups=dict(fixtures=list(items));threshold=.0005585385935855605
        require(set(items)=={'DG06_35','DG31_38'},'archived controls')
    else:
        items,groups,threshold,paired=catalogue(a.pair)
        require(rc.meta['uuid']==paired['uuid'],'matched card')
    ledger=Audit()
    stats=native(score,items)
    rc.sync()
    keys=list(items)
    for i in range(0,len(keys),12):
        batch={k:items[k]for k in keys[i:i+12]}
        X=ledger.batch(batch,False)
        Y=ledger.batch(batch,True)
        for k in batch:
            z=stats[k]
            z.update(grid41=X[k],real21=Y[k])
            z['nominal_valid']=bool(z['inside'] and not z['dropped'] and X[k].get('valid_geometry'))
            z['both_valid']=bool(z['nominal_valid'] and Y[k].get('valid_geometry'))
        save(a.root/'intermediate.json',dict(done=min(len(keys),i+12),n=len(keys),rows=stats,ledger=ledger.ledger))
        print('archived',min(len(keys),i+12),'of',len(keys),flush=True)
    gaps={}
    summaries={}
    if a.fixture:
        for name in items:gaps[name]=match(stats[name],read(a.fixture.parent/'gpu_audit'/name/'verification.json'))
    else:
        a0,p,b0=locate_case(paired)
        for label,folder in [('original',a0),('joint',b0)]:
            summaries[label]=aggregate(items,stats,groups[label],threshold)
            winner=summaries[label]['winner']
            path=folder/'gpu_audit'/label/'verification.json'
            require(paired[label]['F']==summaries[label]['F'] and digest(path)==paired[label]['audit_sha'],'winner intact')
            gaps[label]=match(stats[winner],read(path))
    delta=max(t['scaled_delta']for t in stats.values())
    answer=dict(type='posthoc_archive',source=digest(a.fixture or a.pair/'paired.json'),author=rc.meta,
                script=digest(__file__),kernel=ledger.sha,threshold=threshold,
                common=len(items) if a.fixture else 25,groups=groups,records=stats,
                summary=summaries,maximum_scalar_delta=delta,checks=gaps,ledger=ledger.ledger)
    save(a.root/'census.json',answer)
    print('census',len(items),'max scaled delta',delta,flush=True)
    rc.sync()
    require(delta<1.e-10,'archive scalar mismatch')
if __name__=='__main__':main()

