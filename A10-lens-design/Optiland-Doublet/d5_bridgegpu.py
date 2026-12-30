"""Joint budget for a colour-row inverse and constrained stationary pencils.
Small common sample. Preserve two failed launch logs with their queue IDs.
Run via gpuq and guard.py. No nested scheduling or duplicate candidates.
"""
from pathlib import Path
import sys,os,time,json,hashlib
def run(name='d5_bridgeG',sample='65536',keep='192',quota='112'):
    assert os.environ['DEVICE_RMS']=='gpu'
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=1024**3)
    import d5_backgpu as f,d5_conegpu as g
    from d5_atlasrun import equal
    t0=time.monotonic();cpu=time.process_time()
    seeds='d5_bestApex,r3fit90172,r3fit90103'
    doc={'device':cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        'seeds':seeds,'requested_sample':int(sample),'keep':int(keep),'quota':int(quota),'trial_seed':19721,'arms':[]}
    for key,compare,check in [('F',f.explore,lambda s:f.verify2(s,'12000')),('S',g.go,lambda s:g.verify(s,'1600'))]:
        tag=name+key
        ck=Path('runs/'+tag+'Test.json')
        if not ck.exists():check(tag+'Test')
        ts=time.monotonic()
        if not Path('models/'+tag+'.npz').exists():compare(tag,seeds,sample,keep,'19721',slot='-1',exclude='1',order='1')
        rec=json.loads(Path('runs/'+tag+'.json').read_text())
        assert rec['digest']==hashlib.sha256(Path('models/'+tag+'.npz').read_bytes()).hexdigest()
        tg=time.monotonic()
        if not Path('runs/'+tag+'Equal.json').exists():equal(tag,tag+'Equal',int(quota))
        cp.cuda.Stream.null.synchronize()
        vals=json.loads(Path('runs/'+tag+'Equal.json').read_text())
        doc['arms'].append(dict(tag=tag,confidence_test=ck.name,generation=tg-ts,polish=time.monotonic()-tg,
            measured_quota=vals['quota'],calls=vals['calls_per_model'],detailed=tag+'Equal.json'))
        doc.update(cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-t0,bytes=cp.get_default_memory_pool().total_bytes())
        Path('runs/'+name+'.json').write_text(json.dumps(doc,indent=1)+'\n')
        print('completed',doc['arms'][-1],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
