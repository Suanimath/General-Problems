"""Billed joint glass/geometry continuation from the matching CUDA LDG prefix.
Data access is logged before optical libraries are loaded. No post-selection here.
"""
from time import perf_counter,process_time
T0=perf_counter()
from argparse import ArgumentParser
from ld_inputs import watch,ROOT,DATA,require,read,save
import sys,os,re,hashlib,json,resource
from collections import Counter
VERSIONS=('v1','v1plane','v2sec','v2chord','v3cross','v3zero','v4cone','v4add','v5risk','v5mean')

def arguments():
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',help='new group under data')
    p.add_argument('prefix',help='only the supplied CUDA group under data')
    p.add_argument('--method',default='left')
    p.add_argument('--cap',type=int,help='optional smaller Jacobian cap')
    p.add_argument('--resume',action='store_true',help='debug only, recovered runs require separate resource review')
    p.add_argument('--version',choices=VERSIONS,default='v1')
    a=p.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    require(all(re.fullmatch('[A-Za-z0-9_-]+',v)for v in (a.prefix,a.out)) and a.out!=a.prefix,'groups')
    require(a.resume==(DATA/a.out).exists(),'fresh run or explicit recovery')
    require(a.cap is None or a.cap>0,'positive cap')
    return a

if __name__=='__main__':
    args=arguments()
    access=watch(DATA/args.prefix,DATA/args.out,gpu=True)

import numpy as np
from joint_ldg import Continuation,METHODS,stable
from gpu_runtime import Receipt,fingerprint
from gpu_score import Scalar
from gpu_bundle import Accelerator
from search_cost import Exhausted,digest,under,UPSTREAM,NATIVE
from base_dg import CODE_F
import kernel,fast_dg

def lock_host():
    """Allow only a zero-ray matrix calculation in the CPU tracing library."""
    counts=Counter()
    original=kernel.LIB.six_trace
    def first(*a):
        if int(a[3])!=0:raise RuntimeError('CPU ray trace requested')
        counts['zero_ray_paraxial']+=1
        return original(*a)
    def reject(*args):
        raise RuntimeError('CPU optical backend disabled')
    kernel.LIB.six_trace=first
    for key in ('dg_bundle','dg_bundle_extra','meridional_stop','dg_edges'):
        setattr(fast_dg.BUNDLE,key,reject)
    return counts

def child_cpu():
    stat=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+stat.ru_utime+stat.ru_stime

def code_id():
    names=['gpu_joint.py','gpu_graph.py','focus_envelope.py','joint_ldg.py','gpu_bundle.py','gpu_rays.cu','gpu_score.py','gpu_runtime.py',
          'gpu_cohort.py','base_dg.py','ld_inputs.py','kernel.py','continuous.py','dgopt.py','half_pair.py',
          'half_map.py','shear.py','pairing.py','catalog_search.py','half_starts.py','search_cost.py',
          'fast_dg.py','pupil_test.py','libdg.so','libbundle.so','libcatalog.so',
          'image_dg.py','cold.py','coupled.py','cylinder.py','envelope.py','exec_ldg.py','joint.py',
          'lattice_fit.py','ldg_cli.py','ledger.py','lift.py','mechanical.py','media.py','moves.py',
          'nominal.py','path_dg.py','pivot.py','quality_dg.py','../cooke/common.py',
          '../joint_design/box_price.py','../joint_design/boxls.py','../joint_design/rays.cpp',
          'secant_fit.py','cross_fit.py','gpu_cross.cu','cone_fit.py','gpu_cone.cu','field_profile.py',
          'bundle.cpp','catalog_tree.cpp','aimed_rim.hpp','build.sh']
    return fingerprint(names)

def arrays(rows):
    for item in rows:
        for k in ('ids','z','step'):
            if k in item:item[k]=np.array(item[k])
    return rows

class GpuBranch(Continuation):
    phases=('relax','project','improve','polish')
    def __init__(self,conf,rc,accel,source):
        self.conf=conf
        self.rc=rc
        self.start_phase=0
        if conf['version'].startswith('v5'):self.phases+=('field',)
        if conf['version']!='v1':self.phases+=('plane',)
        self.signature=digest(conf)
        super().__init__(source,rc.dir,conf['method'],conf['cap'],accel=accel,total=conf['total'])
        self.L.interaction={'v3cross':'mixed','v3zero':'zero'}.get(conf['version'])
        self.L.calibration={'v2sec':'secant','v2chord':'chord','v3cross':'secant','v3zero':'secant'}.get(conf['version'])
        if conf['version'].startswith('v4'):
            self.L.calibration='secant'
            self.L.adaptive_price=conf['version']=='v4cone'
        self.M.lanes=39
        self.M.cpu=0.
        self.M.wall=T0
        self.M.until_wall=T0+.85*self.caps['wall_cap']
        self.M.until_cpu=.85*self.caps['cpu_cap']
        self.prev=[]
    def stash(self,done):
        L=self.L;M=self.M
        payload=dict(signature=self.signature,completed=done,milestones=self.milestones,
            anchors=self.anchors,pool=self.pool,selected=self.selected,traces=self.traces,origins=self.origins,
            solver=L.notes,status=L.status(),proposals=L.proposals,nomination=L.nomination,bill=L.stop_bill,
            cuda=L.accel.export(),meter=M.export(),previous=self.prev,wall=perf_counter()-T0,cpu=child_cpu())
        save(self.out/'checkpoint.json',payload)

    def restore(self):
        S=read(self.out/'checkpoint.json')
        require(S['signature']==self.signature,'prefix, versions or budget mismatch')
        self.start_phase=S['completed']
        for k in ('anchors','pool','selected','origins'):setattr(self,k,arrays(S[k]))
        self.seen={stable(t)for t in self.selected}
        self.traces=S['traces'];self.milestones=S['milestones']
        L=self.L;M=self.M;log=S['meter']
        L.notes=S['solver'];L.proposals=S['proposals'];L.nomination=S['nomination']
        L.stop_bill=S['bill']
        for k,x in S['status'].items():setattr(L,k,x)
        M.count=Counter({k:log['spent'][k] for k in M.count})
        M.events=log['events'];M.failures=Counter(log['failures'])
        M.details={k:Counter(v) for k,v in log['by_stage'].items()}
        self.prev=S['previous']+[dict(cuda=S['cuda'],cpu=S['cpu'],wall=S['wall'])]
        M.until_cpu-=sum(t['cpu'] for t in self.prev)
        M.until_wall-=sum(t['wall'] for t in self.prev)
        for t in self.prev:
            M.cpu-=t['cpu'];M.wall-=t['wall']

    def perform(self):
        reason='end'
        try:
            for j,stage in enumerate(self.phases):
                if j<self.start_phase:continue
                getattr(self,stage)()
                self.stash(j+1)
                self.rc.sync()
        except Exhausted as ex:reason=str(ex)
        self.save(reason)
        return reason

    def polish(self):
        if 'field' not in self.phases:return super().polish()
        from field_profile import reserve
        # Change the ceiling only here. The catalogue trajectory is identical
        # to that of v1plane until the final continuous polish.
        full=self.G
        self.G-=2*reserve(self.G)
        try:super().polish()
        finally:self.G=full

    def field(self):
        from field_profile import run
        self.traces.append(dict(kind='field',detail=run(self)))
        self.checkpoint('field',self.selected)

    def plane(self):
        from focus_envelope import project
        self.M.mark('sensor')
        log=project(self)
        self.traces.append(dict(kind='sensor',detail=log))
        self.checkpoint('sensor',self.selected)

    def scores(self):
        """Use exactly the author's scalar and full loss per charged nomination."""
        scalar=Scalar(self.rc)
        q=self.first
        common=min(q['first'],key=lambda x:x['after']['F'])
        win=common['after']
        best='common_'+str(common['index'])
        all_values=[]
        for name,v in self.L.proposals.items():
            result=scalar(v)
            save(self.out/'author'/(name+'.json'),result)
            diff=abs(float(result['F'])-float(v['F']))
            all_values.append([name,result['F'],diff])
            if result['F']<win['F']:
                win={k:result[k] for k in ('q','ids','f','free','F')}
                best=name
        base={v['name'] for v in self.L.nomination if v['tag']!='common_plane'}
        base_scores=[['common_'+str(common['index']),common['after']['F']]]+[
                     [k,t] for k,t,_ in all_values if k in base]
        save(self.out/'champion.json',dict(joint=win))
        return dict(scores=all_values,count=len(all_values),base_best=min(base_scores,key=lambda v:v[1]),best=best,F=win['F'],
                max_abs_difference=max([t[2]for t in all_values],default=0.))

def main(a,access):
    out=DATA/a.out;src=DATA/a.prefix
    rc=Receipt(out)
    origin=read(src/'gpu_origin.json')
    require(set(origin)=={'input','limits','total','device','affinity','dispatch','upstream'},'unexpected origin information')
    require(origin['device']==rc.meta and origin['upstream']==UPSTREAM and origin['dispatch']=='cohort','same device, software and release')
    require(origin['affinity']==sorted(os.sched_getaffinity(0)),'same CPU resources')
    require(origin['input']==digest(read(src/'first.json')) and origin['limits']==digest(read(src/'limits.json')),'budget ID')
    require(a.method in METHODS,'unknown transport')
    config=dict(total=origin['total'],origin=origin,method=a.method,cap=a.cap,version=a.version,code=code_id())
    if a.resume:require(read(out/'config.json')==config,'changed implementation or data')
    else:save(out/'config.json',config)
    count=lock_host()
    acc=Accelerator(rc,graph=True)
    require(a.version in VERSIONS,'unregistered algorithm')
    require(not a.version.startswith('v3') or a.method in ('left','both','full'),'mixed model needs two half groups')
    require(not a.version.startswith('v4') or a.method in ('left','both','full'),'adaptive dual needs two half groups')
    run=GpuBranch(config,rc,acc,src)
    if a.resume:run.restore()
    reason=run.perform()
    before=run.M.snapshot()
    result=run.scores()
    stamp=rc.sync()
    spent=run.M.export()
    t=spent['spent']
    require(under(t,run.caps),'outside cap')
    lanes=t['derivative_rays']*run.M.lanes
    require(lanes<=run.caps['gradients']*NATIVE and lanes+t['rays']<=run.caps['calls']*NATIVE,'lane ceiling')
    result.update(lanes_per_tangent=run.M.lanes,tangent_lane_bound=lanes)
    official=result['count']*2
    require(official==sum(v['designs']for v in stamp['counts'].values()),'unbilled original calls')
    cuda=acc.export()
    measured=[p['cuda'] for p in run.prev]+[cuda]
    require(sum(p['rays']for p in measured)+NATIVE*official==t['rays'] and
            sum(p['derivative_rays']for p in measured)==t['derivative_rays'],'optical meter')
    require(sum(v.get('calls',0) for k,v in spent['by_stage'].items() if k.endswith('/author_reserve'))==official,'paid reserve')
    save(out/'reads.json',access)
    save(out/'cuda.json',cuda)
    elapsed=perf_counter()-T0
    cpu=child_cpu()
    result.update(seed=run.seed,algorithm=a.method,reason=reason,spent=spent,before_replay=before,
            cpu=cpu,wall=elapsed,hosts=count,previous=run.prev,recovered=a.resume,
            within_time=bool(not a.resume and cpu<run.caps['cpu_cap'] and elapsed<run.caps['wall_cap']))
    save(out/'original.json',result)
    print('champion',result['best'],result['F'],'submissions',result['count'],'cpu',cpu,'wall',elapsed,'exit',reason)
if __name__=='__main__':main(args,access)

