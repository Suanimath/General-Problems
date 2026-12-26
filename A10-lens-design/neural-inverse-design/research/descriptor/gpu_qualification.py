"""Qualify CUDA ports without using CPU data as search inputs or ranking data.

Read only two held-away development fixtures and known scalar tests. No proposals.
Save separate launch, billing and result provenance under a GD qualification tag.
"""
from gpu_records import read,save,sha,require,DATA,validate,resources,np,Path,ArgumentParser
from gpu_runtime import fingerprint
import shutil,gzip,json
from collections import Counter

def kernel_evidence(src,target):
    """Preserve a compact CUDA event trace with no host paths or addresses."""
    files=list(src.rglob('*.trace.json.gz'))
    if not files:return dict(available=False)
    f=files[-1]
    rec=read(src/'qualification.json')
    if rec['profiler'].get('count',0)==0:return dict(available=False)
    require(sha(f)==rec['profiler']['sha'],'trace hash')
    records=json.loads(gzip.decompress(f.read_bytes()))['traceEvents']
    names={e['pid']:e.get('args',{}).get('name','') for e in records if e.get('name')=='process_name'}
    pids={k for k,v in names.items()if 'gpu' in v.lower() or 'cuda' in v.lower()}
    groups={};events=[]
    for tag in ('author_on_gpu','alternative_on_gpu'):
        region=next(e for e in records if e.get('name')==tag and e.get('ph')=='X')
        matches=[e for e in records if e.get('pid') in pids and e.get('ph')=='X'
                 and region['ts']<=e['ts']<region['ts']+region['dur']]
        hist=Counter(e.get('name','unknown') for e in matches)
        require(hist and all('/home/' not in name and '/Users/' not in name for name in hist),'named device events')
        groups[tag]=dict(duration_us=region['dur'],n=len(matches),frequency=hist,
            noncopy=sum(n for name,n in hist.items()if not name.startswith(('Memcpy','Memset'))))
        events.extend([tag,e['name'],e['ts']-region['ts'],e['dur']] for e in matches)
    for k in ('paraxial','propagate','footprint','slacks','residual'):
        require(groups['alternative_on_gpu']['frequency'][k]==1,k)
    save(target/'device_events.json',dict(sha256=sha(f),units='microseconds',columns=['annotation','name','relative_start','duration'],
                                      groups=groups,events=events))
    return {k:dict(n=v['n'],noncopy=v['noncopy'])for k,v in groups.items()}

def compare_wave(folder):
    cpu=DATA/'DG32'
    cases=read(folder/'candidates.json')
    original=read(cpu/'subset.json')
    require(set(cases)=={'DG06_35','DG31_38'},'qualification set')
    errors={}
    for name,z in cases.items():
        require(original[name]==z,'fixture inputs')
        path=folder/'gpu_audit'/name
        o=read(path/'author.json')
        v=read(path/'verification.json')
        require(o['q']==z['q'] and o['ids']==z['ids'] and o['F']==v['F'],'replay identity')
        a=v['grid41']
        b=read(cpu/('grid_'+name+'.json'))
        t=v['transfer21']
        d=read(cpu/(name+'_r32_104.json'))
        row=dict(author=abs(o['delta']),lattice=abs(v['independent_F_error']))
        def diff(k,x,y):
            x=np.array(x);y=np.array(y)
            require(x.shape==y.shape,k+' dimensions')
            row[k]=float(np.max(np.abs(x-y)))
        for k in ('efl','angles','poly_um','lateral_um','distortion','sensor','min_forward','h_max',
                    'min_gap','common_gap','gaps','common','ntrace'):
            diff('dense_'+k,a[k],b[k])
        for k in ('worst_mtf','worst_d'):diff(k,t[k],d[k])
        diff('fields',t['fields'],d['angles'])
        for k in ('mtf','mono','flux'):diff(k,t[k],[u[k]for u in d['data']])
        flux=np.array(t['flux'])
        norm=np.stack([np.ones_like(flux),flux],axis=-1)[:,:,None,:]
        for k in ('real','imag'):
            diff(k,norm*t['mono_'+k],[u[k]for u in d['data']])
        require(all(np.isfinite(val)for val in row.values()),'nonfinite replay')
        require(max(row.values())<1.e-7 and max(row['author'],row['lattice'])<1.e-10,
                f'independent wave comparison {name} {row}')
        errors[name]=row
    return errors

def archive(src,dest,files):
    rec=read(src/'gpu.json')
    rs=resources(src)
    validate(rec,rs)
    save(dest/'hardware_cost.json',rs)
    for k in ['gpu.json',*files]:
        shutil.copyfile(src/k,dest/k)
    shutil.copyfile(src/'telemetry.jsonl',dest/'upstream.jsonl')
    return rec

def run(a):
    x=archive(a.kernels,a.dest/'kernels',['scores.json','kernel.json'])
    y=archive(a.scalar,a.dest/'scalar',['qualification.json','batch_census.json','batch_values.npz'])
    z=archive(a.wave,a.dest/'wave',[])
    for key in ('uuid','sm','model','driver','versions','tf32_override','x64'):
        require(x[key]==y[key]==z[key],'environment mismatch')
    gpu=read(a.kernels/'kernel.json')
    require(gpu['cuda']['sha256']==sha(Path('gpu_rays.cu')) and
            gpu['cuda']['graphs']['executions']>0 and gpu['cuda']['counts']['glass_pairs']['designs']>0,'CUDA input')
    terms=read(a.scalar/'qualification.json')
    require(terms['mask_disagreements']==0 and terms['relative_delta']<1.e-8 and terms['same_order'],'score checks')
    field=compare_wave(a.fixture)
    shutil.copytree(a.fixture,a.dest/'wave'/'fixtures',dirs_exist_ok=True)
    driver=fingerprint(['gpu_qualification.py','gpu_diagnostic.py','check_gpu.py','gpu_graph.py',
           'gpu_bundle.py','gpu_rays.cu','gpu_verify.py','gpu_wave.cu','aim.hpp','wave.cpp'])
    out=dict(error=field,events=kernel_evidence(a.scalar,a.dest/'scalar'),driver=driver,numeric=gpu['diffs'],graphs=gpu['cuda']['graphs'],cuda_uuid=x['uuid'],
        jax={k:terms[k]for k in ('mask_disagreements','relative_delta','term_delta','sum_delta','same_order','profiler')})
    save(a.dest/'check.json',out)
    print('maxima',max(abs(x)for y in field.values()for x in y.values()),max(v[1]for v in out['numeric'].values()))
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['kernels','scalar','wave','fixture','dest']:p.add_argument(k,type=Path)
    run(p.parse_args())

