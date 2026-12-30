"""Guarded optical diagnostics. No scheduler, overwrite, or implicit export."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIR={'wide':ROOT/'Optiland-WideAngle','rms':ROOT/'Optiland-RMS'/'round3',
     'doublet':ROOT/'Optiland-Doublet'}


def _object(pairs):
    data={}
    for key,value in pairs:
        if key in data:raise ValueError('duplicate JSON key: '+key)
        data[key]=value
    return data


class Inputs:
    """One immutable file view per invocation, shared by all batch commands."""
    def __init__(self):
        self.files={}
        self.cache={}
        self.catalogs={}
        self.device_catalogs={}
        self.models={}
        self.plans={}

    def read(self,path):
        p=Path(path).resolve()
        if p not in self.cache:
            data=p.read_bytes()
            self.files[str(p)]=hashlib.sha256(data).hexdigest()
            self.cache[p]=json.loads(data,object_pairs_hook=_object)
        return self.cache[p]

    def digest(self,path):
        self.read(path)
        return self.files[str(Path(path).resolve())]

    def model(self,task,name):
        from optics_lab.optics import prescription
        key=task,Path(name).resolve()
        if key not in self.models:
            self.models[key]=prescription(self.read(key[1]),catalog(self,task),task)
        return self.models[key]

    def plan(self,task,name):
        from optics_lab.paraxial import LocalABCD
        key=task,Path(name).resolve()
        if key not in self.plans:
            self.plans[key]=LocalABCD(self.model(task,name).rows)
        return self.plans[key]


def catalog(src,task):
    if task in src.catalogs:return src.catalogs[task]
    folder=DIR[task]
    g=dict(src.read(folder/'glass.json'))
    deny=set(src.read(folder/'excluded.json'))
    if task=='wide':
        bulk=src.read(folder/'runs/bulk_power.json')['known']
        g={k:v for k,v in g.items() if k in bulk}
    elif task=='rms':
        g.update(src.read(folder/'runs/q4_catalog.json')['new'])
    else:
        for k,v in src.read(folder/'runs/r2_qualify.json')['frozen_n_and_k'].items():
            g.setdefault(k,v)
            deny.discard(k)
    src.catalogs[task]={k:v for k,v in g.items() if k not in deny}
    return src.catalogs[task]


def wide_evidence(src,path,report,edges=None,*,derivative=False):
    from optics_lab.binding import CATALOG,bind,dense
    lens=src.model('wide',path)
    plan=src.plan('wide',path)
    hashes={k:src.digest(DIR['wide']/k) for k in CATALOG}
    args=(lens,plan,src.digest(path),hashes,report)
    if derivative:
        from optics_lab.levers import registration_response
        _,out,states=dense(*args)
        out['response']=registration_response(lens,plan,states)
        return out
    if edges is None:return dense(*args)[1]
    return bind(*args,edges)


def run(a,src):
    if a.cmd=='contrast':
        from optics_lab.contrast import attribute
        return attribute(src.read(a.reference),src.read(a.candidate))
    if a.cmd=='budget':
        from optics_lab.budget import bounds
        return bounds(src.read(a.report),target=a.target,shift_um=a.shift_um,side=a.side)
    if a.cmd=='bind':
        return wide_evidence(src,a.lens,src.read(a.report),src.read(a.edges))
    if a.cmd=='batch':return _batch(src,a.manifest)
    lens=src.model(a.task,a.lens)
    info=lens.metadata()
    if a.cmd=='clearance':
        from optics_lab.clearance import inspect
        info['clearance']=inspect(lens,radii=src.read(a.radii) if a.radii else None,
              tolerances=src.read(a.tolerances) if a.tolerances else None,short=a.show)
        return info
    from optics_lab.swap import attenuation
    bulk=src.read(DIR['wide']/'runs/bulk_power.json')['known'] if a.task=='wide' else None
    if a.cmd=='levers' and a.task=='wide':
        if not a.report:raise ValueError('wide levers requires --report from the same W6 disk lens')
        info.update(wide_evidence(src,a.lens,src.read(a.report),derivative=True))
        return info
    if a.cmd=='levers' and a.report:raise ValueError('--report is for wide registration only')
    if a.cmd in ('trace','aim','spot','levers'):
        alpha=attenuation(lens,bulk) if bulk is not None else None
        if a.cmd=='trace':
            from optics_lab.rays import trace_seeds
            info.update(trace_seeds(lens.rows,src.read(a.rays),stop=lens.stop,
                                    alpha=alpha,summary=a.summary))
        elif a.cmd=='aim':
            from optics_lab.rays import aim
            info.update(aim(lens,src.plan(a.task,a.lens),src.read(a.rays),
                            alpha=alpha,summary=a.summary))
        else:
            from optics_lab.spot import spot
            info.update(spot(lens,src.plan(a.task,a.lens),a.task,alpha=alpha,
                             target=getattr(a,'target',None),derivative=a.cmd=='levers'))
        return info
    plan=src.plan(a.task,a.lens)
    info.update(plan.summary())
    if a.cmd=='response':
        info['response']=plan.response(lens.names)
    elif a.cmd in ('swap','swap2'):
        from optics_lab.swap import search
        selected=[a.slot] if a.cmd=='swap' else a.slots
        info.update(search(lens,plan,catalog(src,a.task),bulk,selected,
                           a.keep,a.compensate,a.bulk_weight,task=a.task,follow=a.replay,
                           cache=src.device_catalogs))
    elif a.cmd!='abcd':raise ValueError('unknown tool')
    return info


class Parser(argparse.ArgumentParser):
    def error(self,message):
        raise ValueError(message)


def parser(batch=False):
    p=Parser(allow_abbrev=False)
    if not batch:p.add_argument('--out',required=True)
    sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('abcd','response','trace','aim','spot','levers','clearance','swap','swap2'):
        z=sub.add_parser(cmd,allow_abbrev=False)
        z.add_argument('task',choices=list(DIR))
        z.add_argument('lens')
        if cmd in ('trace','aim'):
            z.add_argument('rays')
            z.add_argument('--summary',action='store_true')
        if cmd in ('swap','swap2'):
            if cmd=='swap':z.add_argument('--slot',type=int,required=True)
            else:z.add_argument('--slots',nargs=2,type=int,required=True)
            z.add_argument('--keep',type=int,default=12)
            z.add_argument('--compensate',action='store_true')
            z.add_argument('--bulk-weight',type=float,default=0.)
            z.add_argument('--replay',type=int,default=0)
        if cmd=='clearance':
            z.add_argument('--radii')
            z.add_argument('--tolerances')
            z.add_argument('--show',type=int,default=12)
        if cmd=='spot':z.add_argument('--target',type=float)
        if cmd=='levers':z.add_argument('--report')
    z=sub.add_parser('contrast',allow_abbrev=False)
    z.add_argument('reference');z.add_argument('candidate')
    z=sub.add_parser('budget',allow_abbrev=False)
    z.add_argument('report')
    z.add_argument('--target',type=float,default=.0028)
    z.add_argument('--shift-um',type=float,default=5.)
    z.add_argument('--side',type=int,choices=[16,32,64,128],default=64)
    z=sub.add_parser('bind',allow_abbrev=False)
    z.add_argument('lens');z.add_argument('report');z.add_argument('edges')
    if not batch:sub.add_parser('batch').add_argument('manifest')
    return p


def _batch(src,manifest):
    """Single device context, no nested scheduling, no shell or external commands."""
    from o6host import pulse
    manifest=src.read(manifest)
    if not isinstance(manifest,dict) or not 1<=len(manifest)<=32:
        raise ValueError('batch expects 1–32 named commands')
    p=parser(batch=True)
    jobs={}
    for name,tokens in manifest.items():
        if (not name or not isinstance(tokens,list) or not all(isinstance(t,str) for t in tokens)
                or any(t in ('--help','-h') for t in tokens)):
            raise ValueError('expected a named argument list')
        job=p.parse_args(tokens)
        if job.cmd in ('trace','aim') and not job.summary:
            raise ValueError('batch ray reports require --summary')
        jobs[name]=job
    records={}
    for name,job in jobs.items():
        try:
            record=dict(completed=True,result=run(job,src))
        except (ValueError,KeyError,FileNotFoundError) as exc:
            record=dict(completed=False,error=type(exc).__name__,message=str(exc))
        records[name]=dict(arguments=manifest[name],**record)
        pulse()
    return dict(records=records,all_completed=all(v['completed'] for v in records.values()),
                cached_models=len(src.models),cached_plans=len(src.plans),
                cached_gpu_catalogs=list(src.device_catalogs))


def _sources():
    here=Path(__file__).resolve().parent
    files=[f for f in here.iterdir() if f.suffix in ('.py','.cu','.cuh')]
    files.extend([ROOT/'o6host.py',DIR['wide']/'w6audit.py',DIR['wide']/'w6audit.cu',
                  DIR['wide']/'w6clear.py',DIR['wide']/'w6clear.cu'])
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def _publish(out,record):
    tmp=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=out.parent,
                prefix='.'+out.name+'.',suffix='.partial',delete=False) as f:
            tmp=Path(f.name)
            json.dump(record,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp,out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def main():
    a=parser().parse_args()
    out=Path(a.out)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    if not out.parent.is_dir():raise FileNotFoundError(out.parent)
    from o6host import ident,pulse
    from optics_lab.optics import FLAGS
    src=Inputs()
    sources=_sources()
    record=dict(tool=a.cmd,version=2,official=False,device=ident(),arguments=vars(a),
                cuda_flags=FLAGS,precision='float64',cwd=str(Path.cwd()))
    record['result']=run(a,src)
    pulse()
    if _sources()!=sources:raise RuntimeError('source files changed during run')
    record.update(inputs_sha256=src.files,source_sha256=sources)
    _publish(out,record)
    print('wrote',out,flush=True)
    if a.cmd=='batch' and not record['result']['all_completed']:
        raise SystemExit('incomplete batch: see recorded failures')


if __name__=='__main__':main()
