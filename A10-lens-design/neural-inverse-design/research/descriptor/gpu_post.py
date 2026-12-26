"""Check post-selection CUDA experiment receipts and publish small, portable records.

Raw PSF arrays are referenced by SHA-256 and included in the experiment ZIP.
A finite-window result outside its convergence tolerances remains unresolved.
"""
from gpu_records import *
from fractions import Fraction
import os
from collections import Counter
from gpu_compare import same_device

def compact(rec,dest):
    rs=resources(rec)
    data=read(rec/'gpu.json')
    validate(data,rs)
    ref=read(Path(os.environ['DG_POST_DEVICE']))['config']['device'] if 'DG_POST_DEVICE' in os.environ else read(DATA/'GD02first/check.json')['device']
    same_device(data,ref)
    save(dest/'hardware_cost.json',rs)
    shutil.copyfile(rec/'gpu.json',dest/'gpu.json')
    shutil.copyfile(rec/'telemetry.jsonl',dest/'upstream.jsonl')
    return data

def label_refs(inputs):
    d={}
    for p in inputs:
        for name,v in read(p).items():
            require(name not in d,'duplicate key')
            d[name]=(p,v,p.parent/'gpu_audit'/name)
    return d

def psf(path,dest,files):
    rc=compact(path,dest)
    cfg=read(path/'psf_config.json');ledger=read(path/'psf_cost.json')
    require(cfg['uuid']==rc['uuid'] and cfg['code']==sha(ROOT/'gpu_psf.py'),'version')
    require(all(x['cuda_id']==0 and x['dtype']=='complex128' and x['intensity']=='float64' and x['nyquist_ratio']<1.
            for x in ledger['sums']),'direct integration')
    require(all(x['cuda_id']==0 and x['dtype']=='float64'for x in ledger['bundles']),'CUDA ray positions')
    for name in ('psf_config.json','psf_cost.json'):shutil.copyfile(path/name,dest/name)
    out={}
    for name,(file,v,base) in label_refs(files).items():
        p=path/name
        q=read(p/'psf.json')
        ref=read(base/'verification.json')
        require(sha(file)==q['input'] and ref['F']==q['F'] and cfg['rays']==ref['source_sha256'],'fixed winner/source')
        target=dest/name;target.mkdir(exist_ok=True)
        shutil.copyfile(p/'psf.json',target/'psf.json')
        arrays=np.load(p/'power.npz',allow_pickle=False)
        hashes={}
        y={}
        for mode in [False,True]:
            label='stop'if mode else 'entrance'
            scope=[r for r in q['records'] if r.get('fine',r)['aimed']==mode]
            require(len(scope)==cfg['fields'],'fields')
            ok=[];overlap=[]
            for r in scope:
                if not r.get('converged'):continue
                f=r['fine'];m=f['poly']
                require(.96<m['energy']<1.001 and r['l1']<.001 and f['min_forward']>0.,'resolution status')
                key=label+'_%04d'%int(round(f['angle']*100))
                a=arrays[key]
                require(a.dtype==np.float64 and a.shape==(cfg['size'],cfg['size']) and a.min()>=0. and
                      abs(float(a.sum())-m['energy'])<1.e-11,'energy on disk')
                hashes[key]=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                ok.append(r)
                if not mode and 'mtf'in ref.get('transfer21',{}):
                    tr=ref['transfer21']
                    ids=np.flatnonzero(np.isclose(tr['fields'],f['angle'],atol=1.e-10,rtol=0))
                    require(len(ids)==1,'fixed field')
                    v0=np.asarray(tr['mtf'][ids[0]])[:,0].reshape(2,2).T
                    overlap.append(float(np.max(abs(v0-m['mtf']))))
            entry=dict(n=len(scope),resolved=len(ok),all_resolved=len(ok)==len(scope),
                       missing_angles=[x.get('fine',x)['angle'] for x in scope if not x.get('converged')],
                       worst_MTF_delta_from_overlap=max(overlap,default=None))
            if ok:
                entry.update(resolved_L1=max(x['l1']for x in ok),
                       resolved_min_window_power=min(x['fine']['poly']['energy']for x in ok))
            if len(ok)==len(scope):
                q0=[x['fine']['poly'] for x in ok]
                for k in ('radius50_um','radius80_um'):
                    entry['worst_'+k]=max(t[k]for t in q0)if all(t[k]is not None for t in q0) else None
                entry['worst_EE']=np.min([t['ee']for t in q0],axis=0)
                entry['worst_MTF']=np.min([t['mtf'] for t in q0],axis=(0,1))
                entry['radii_um']=q0[0]['radii_um']
                entry['frequencies']=q0[0]['freq']
                entry['worst_RMS_um']=max(x['fine']['rms_um']for x in ok)
            y[label]=entry
        y.update(power_sha=sha(p/'power.npz'),resolved_array_sha=hashes,audit=sha(base/'verification.json'),F=ref['F'])
        if cfg['fixture']:
            tests=read(p/'nufft_check.json')
            require(max(tests.values())<1.e-7 and all(y[z]['all_resolved']for z in ['stop','entrance']),'control')
            y.update(fixture=tests)
        arrays.close()
        out[name]=y
    if cfg['fixture']:
        airy=read(path/'airy.json')
        require(len(airy)==2 and max(t['max_pixel']for t in airy)<1.e-9,'analytic control')
        save(dest/'airy.json',airy)
    cost=dict(numerical_designs=sum(t['designs']for t in rc['counts'].values()),
              sums=len(ledger['sums']),fmacc=sum(t['multiply_adds']for t in ledger['sums']),
              ray_requests=sum(t['rays']for t in ledger['bundles']),untraced=sum(int(t['status']!=0)for t in ledger['bundles']))
    save(dest/'check.json',dict(records=out,cost=cost))
    for k,v in out.items():print(k,'PSF',v['entrance']['resolved'],v['stop']['resolved'],v['stop'].get('worst_EE'))

def enclosures(path,dest,files):
    meta=compact(path,dest)
    spec=read(path/'specification.json')
    cost=read(path/'cost.json')
    require(cost['source']==spec['source']==sha(ROOT/'gpu_enclose.cu') and
       spec['script']==sha(ROOT/'gpu_enclose.py'),'enclosure sources')
    require(cost['devices']==[0] and cost['precise_type']=='float64' and spec['sentinels']['failures']==0 and
            spec['sentinels']['checks']>=1000 and spec['device']['uuid']==meta['uuid'],'CUDA qualification')
    checked={};total=0
    for name,(source,v,audit) in label_refs(files).items():
        r=read(path/name/'enclosures.json')
        require(sha(source)==r['file'] and r['F']==v['F'] and r['audit']==sha(audit/'verification.json'),'submitted aperture')
        if spec['fixture']:
            pt=r['checks']
            require(pt['sweeps']==2*pt['n']==2*pt['box']['n'] and
                   all(t['maximum_outside_mm_or_derived_units']<1.e-7 and len(t['max_by_column'])==37 and
                       t['gradient_count']==18*t['n'] and t['max_derivative_gap']<1.e-7
                       for t in (pt,pt['box'])),'point and box comparison')
        for label in ('nominal','actual'):
            if label not in r:continue
            d=r[label]
            if 'tree' not in d:
                require(not d['certified'] and d['geometry']['status']!=0,'failed geometry')
                continue
            a=d['tree']
            require(a['actual']==(label=='actual') and a['R']==(spec['R']if a['actual'] else 1.),'domain')
            volume=Fraction(0);expected=6
            for i,level in enumerate(a['levels']):
                ended=level['passed']+level['outside']+level['blocked']
                require(level['depth']==i and level['total']==expected==ended+level['unresolved'],'tree')
                require(sum(level['codes'].values())==expected and
                        sum(v for k,v in level['codes'].items()if int(k)>0)==level['unresolved'],'return codes')
                require(not level['passed'] or min(level['margins'])>0.,'cell margin')
                volume+=Fraction(ended,8**i)
                expected=level['unresolved']*8
            require(1<=len(a['levels'])==a['depth']+1 and a['cells']==sum(t['total']for t in a['levels']),'enclosure count')
            require(expected==8*a['unresolved'] and volume+Fraction(a['unresolved'],8**a['depth'])==6,'volume')
            require(a['closed']==d['certified']==(a['unresolved']==0 and a['passed_cell_minima'] is not None),'closed')
            require(d['geometry']['status']==0 and d['geometry']['minimum_gap_lower_mm']>0.,'clearance')
            total+=a['cells']
        require(r['certified_both']==all(r.get(k,{}).get('certified',False)for k in ['nominal','actual']),'scope')
        save(dest/name/'enclosures.json',r)
        checked[name]=dict(both=r['certified_both'],same=r.get('same_apertures',False),
               pending={k:r.get(k,{}).get('tree',{}).get('unresolved')for k in ['nominal','actual']})
    require(cost['threads'].get('octants',0)==total,'device count')
    save(dest/'specification.json',spec);save(dest/'cost.json',cost)
    save(dest/'check.json',dict(cells=total,checks=checked))
    print(total,checked)

def derivative(path,dest):
    rc=compact(path,dest)
    record=read(path/'derivatives.json')
    require(record['code']==sha(ROOT/'gpu_derivatives.py') and record['source']==sha(DATA/'DG32/subset.json'),'gradient inputs')
    require(len(record['rows'])==rc['counts']['reverse_free']['designs']==32 and
       record['cuda']['device']==rc['uuid'],'reverse and forward devices')
    delta=[]
    for x in record['rows']:
        a,b=np.array(x['reverse']),np.array(x['tangent'])
        require(a.shape==b.shape==(19,) and abs(x['author']-x['independent'])<1.e-10,'gradient dimensions')
        delta.append(max(abs(a-b)/np.maximum(1.,abs(a))))
    require(max(delta)==record['maxima']['scaled_max'] and max(delta)<1.e-8,'derivative error')
    save(dest/'derivatives.json',record)
    print('32 matched derivatives',record['maxima'])

def census(path,dest,src):
    rc=compact(path,dest)
    r=read(path/'census.json')
    require(sha(src)==r['source'] and rc['uuid']==r['author']['uuid'] and r['script']==sha(ROOT/'gpu_archive.py'),'census source')
    n=len(r['records'])
    require(sum(x['designs']for x in rc['counts'].values())==n and r['maximum_scalar_delta']<1.e-10,'census bills')
    require(max([d for a in r['checks'].values()for d in a.values()],default=0.)<1.e-7,'measurements')
    require(all(t['dtype']=='float64' and t['cuda_id']==0 for t in r['ledger']),'grid device')
    full=sum(t['requests']for t in r['ledger'])
    require(full==n*(168510+49455),'per-design verification requests')
    save(dest/'census.json',r)
    print(n,full,r['maximum_scalar_delta'],r['summary'])

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=('psf','interval','archive','derivatives'))
    ap.add_argument('source',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('inputs',nargs='*',type=Path)
    a=ap.parse_args()
    if a.experiment=='psf':psf(a.source,a.dest,a.inputs)
    if a.experiment=='interval':enclosures(a.source,a.dest,a.inputs)
    if a.experiment=='archive':census(a.source,a.dest,a.inputs[0])
    if a.experiment=='derivatives':derivative(a.source,a.dest)

