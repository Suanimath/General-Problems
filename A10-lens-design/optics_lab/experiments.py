"""Named experiments, launched inside optics_lab.stage only."""
import gc,sys,time,traceback
from .cli import DIR

def confirm(src,save):
    """Re-open the persisted lens in a new CUDA process. Check all raw bytes."""
    from .optics import cp,dump,require
    sys.path.insert(0,str(DIR['wide']))
    from .wide_search import w6audit,review,REF
    folder=DIR['wide'].parent/'optics_lab/results/j3030'
    stored=src.read(folder/'contact.disk.json')
    anchor=src.read(folder/'anchor.disk.json')
    path=folder/'w6lab_contact.optiland.json'
    if src.digest(path)!=stored['lens_sha256'] or src.digest(REF)!=anchor['lens_sha256']:
        raise ValueError('unexpected lens bytes')
    info=review(src,path,w6audit.Engine(fft_check=True),'replay',save,anchor)
    if not info.get('better_both'):raise ValueError('recheck rejected')
    new=src.read('runs/replay.disk.json')
    if not new['catalog_sha256']==stored['catalog_sha256']==anchor['catalog_sha256']:
        raise ValueError('catalog drift')
    def metrics(d):return cp.asarray([d[k]['score'] for k in ('grid256','grid512')],cp.float64)
    a,b,c=metrics(anchor),metrics(stored),metrics(new)
    require((cp.abs(b-c)<1.e-12)&(c<a),'score drift')
    info.update(direct=dump(c),direct_minus_old=dump(c-b),percent_drop=dump(100.*(a-c)/a),
                gap_to_0028=dump(c-.0028),required_percent_drop=dump(100.*(c-.0028)/c))
    save('confirmed',info)
    return info

def paired(src,save):
    """Share one small lease serially, with isolated receipts for each search."""
    from .optics import cp,pulse
    from .cli import run,parser
    commands=['confirm','rms1','doublet1','wide_response','joint']
    anchor=str(DIR['wide']/'models/w6blank2.optiland.json')
    extra={'wide_response':['response','wide',anchor],'joint':[
        'swap2','wide',anchor,'--slots','4','5','--compensate','--keep','8','--replay','2']}
    summary={'errors':[],'stages':{}}
    for cmd in commands:
        start=time.monotonic()
        print('starting stage',cmd,flush=True)
        try:
            if cmd=='confirm':
                summary['stages'][cmd]=dict(completed=True,replay=confirm(src,save))
            elif cmd in extra:
                result=run(parser(batch=True).parse_args(extra[cmd]),src)
                save(cmd,result)
                summary['stages'][cmd]={'completed':True,'reasons':result.get('reasons')}
            else:
                summary['stages'][cmd]={'completed':True,'arms':execute(cmd,src,save)}
        except (ValueError,ArithmeticError,KeyError,TypeError,ImportError) as exc:
            traceback.print_exc()
            summary['errors'].append(cmd)
            summary['stages'][cmd]={'completed':False,'error':str(exc)}
        pulse(True)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        summary['stages'][cmd]['wall_s']=time.monotonic()-start
        save('receipt_'+cmd,summary['stages'][cmd])
    return summary

def execute(cmd,src,save):
    if cmd=='confirm':return confirm(src,save)
    if cmd=='paired1':
        return paired(src,save)
    elif cmd.startswith('angular'):
        sys.path.insert(0,str(DIR['wide']))
        from .angular import experiment
    elif cmd.startswith('hinge'):
        sys.path.insert(0,str(DIR['wide']))
        from .hinge import experiment
    elif cmd.startswith('wide'):
        sys.path.insert(0,str(DIR['wide']))
        from .wide_search import experiment
    elif cmd.startswith('rms'):
        sys.path.insert(0,str(DIR['rms']))
        from .rms_search import experiment
    elif cmd.startswith('doublet'):
        sys.path.insert(0,str(DIR['doublet']))
        from .doublet_search import experiment
    else:raise ValueError(cmd)
    return experiment(cmd,src,save)
