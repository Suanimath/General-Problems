"""Run the pinned LDG-EA experiment in one resident CUDA process, preserving the author's control flow.

'serial' calls the original scalar objective. 'vmap' uses the factory's own batch
method only across a pycma ask(). No altered population, oversampling or padding.
For independent checks, capture the complete (x,loss) tape with --tape.
"""
from pathlib import Path
from argparse import ArgumentParser
from functools import lru_cache
from collections import deque
import sys, os, json, hashlib, time, importlib, inspect
import numpy as np
from base_dg import ROOT,UPSTREAM,save,require,read
from gpu_runtime import Receipt,digest,fingerprint
from ldg_cli import cli,precheck

def load_release():
    """Keep thread limits, preserve CUDA variables for the original launcher."""
    from lensgopt.optimization.ldg_ea import threading_env as te
    old=te.build_limited_env
    def cuda_env(**kw):
        env=old(**kw)
        for k in ('CUDA_VISIBLE_DEVICES','JAX_PLATFORM_NAME','JAX_PLATFORMS'):
            env[k]=os.environ[k]
        return env
    te.build_limited_env=cuda_env
    sys.path.insert(0,str(Path(os.environ['LDG'])/'examples/ldg-ea-application'))
    import run_lens_ldgea_experiment as experiment
    from lensgopt.optimization.ldg_ea import runner,worker_main as worker
    return experiment,runner,worker

def hashfile(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class Author:
    def __init__(self,worker,receipt,mode,tape):
        self.worker=worker
        self.rc=receipt
        self.mode=mode
        self.tape=tape
        self.pending=deque()
        self.record=None
        self.current=None
        self.new_class=worker._load_objective_class('double-gauss')
        self.build=worker._build_descriptor_problem
        worker._load_objective_class=self.load
        worker._build_descriptor_problem=self.problem
        if mode=='cohort':
            from gpu_cohort import ask
            self.block=lambda pts:ask(self,pts)
        if mode in ('vmap','cohort'):
            import cma
            self.fmin=cma.fmin2
            cma.fmin2=self.batched_cma
        else:require(mode=='serial','unsupported dispatch')

    def load(self,topology):
        require(topology=='double-gauss','geometry')
        return self.get

    @lru_cache(None)
    def get(self,**kw):
        obj=self.new_class(**kw)
        suffix='free' if kw['sensor_z_mode']=='optimize' else 'paraxial'
        obj._f_loss=self.rc.wrap('scalar_'+suffix,obj._f_loss)
        if obj._f_grad is not None:obj._f_grad=self.rc.wrap('gradient_'+suffix,obj._f_grad)
        return obj

    def problem(self,**kw):
        require(not kw['inverse_curvatures'] and kw['sensor_z_mode']=='paraxial_solve','official encoding only')
        data=self.build(**kw)
        self.current=data
        orig=data['evaluate']
        cells=dict(zip(orig.__code__.co_freevars,orig.__closure__,strict=True))
        loss_cell=cells['loss_fn']
        loss_cell.cell_contents=self.rc.wrap('search_scalar',loss_cell.cell_contents)
        self.ids=np.asarray(cells['packed_material_ids'].cell_contents)
        require(self.ids.dtype==np.float64 and np.array_equal(self.ids,data['descriptor'][10:]),'materials or dtype')
        self.invalid=kw['invalid_loss_value']
        require(not self.pending,'queue')
        self.record=[] if self.tape else None
        self.fingerprint=hashlib.sha256()
        self.count=0
        self.begin=self.last=time.perf_counter()
        self.packet_time=0.
        self.calls={}
        def relay(x):
            if self.pending:
                expected,value=self.pending.popleft()
                require(np.array_equal(x,expected),'candidate order or transform')
            else:value=orig(x)
            if self.tape:self.record.append(np.r_[x,value])
            self.count+=1
            self.fingerprint.update(np.ascontiguousarray(x).tobytes())
            if self.count%1000==0:
                now=time.perf_counter()
                if now-self.last>20:
                    save(self.rc.dir/'live.json',dict(job=self.index,n=self.count,elapsed=now-self.begin,
                          cpu=time.process_time()-self.cpu0,packet_seconds=self.packet_time))
                    self.last=now
            return value
        data['evaluate']=relay
        return data

    @lru_cache(None)
    def vmap(self):
        return self.rc.wrap('search_vmap',self.current['objective'].factory.make_vmap_loss(),True)

    def block(self,points):
        """Avoid distinct XLA programs for every BIPOP size. All blocks are real."""
        parts=[]
        x=np.array(points,dtype=np.float64,order='C')
        n=len(points)
        i=0
        while i<n:
            count=next(d for d in (96,48,24,12,8,4,2,1) if d<=n-i)
            if count==1:
                # No uncharged dummy inputs. The final single point uses the same scalar trace.
                raw=self.current['objective']._f_loss(x[i],self.ids)
                parts.append(np.array([float(raw)]))
            else:
                g=np.tile(self.ids,(count,1))
                parts.append(np.asarray(self.vmap()(x[i:i+count],g)))
            self.calls[count]=self.calls.get(count,0)+1
            i+=count
        values=np.concatenate(parts)
        require(values.shape==(n,), 'population loss shape')
        return np.where(np.isfinite(values),values,self.invalid).tolist()

    def batched_cma(self,budgeted,*args,**kw):
        from lensgopt.optimization.ldg_ea._optimizer_base import MaxFunctionEvaluationsExceeded
        require('parallel_objective' not in kw and len(self.pending)==0,'CMA call')
        def population(points):
            n=min(len(points),budgeted.remaining_evals)
            if n==0:raise MaxFunctionEvaluationsExceeded()
            t=time.perf_counter()
            values=self.block(points[:n])
            self.packet_time+=time.perf_counter()-t
            self.pending.extend(zip(points[:n],values,strict=True))
            result=[budgeted(p) for p in points[:n]]
            require(not self.pending and result==values,'scalar accounting')
            if n<len(points):raise MaxFunctionEvaluationsExceeded()
            return result
        return self.fmin(budgeted,*args,parallel_objective=population,**kw)

    def call(self,idx,job,paths):
        self.index=idx
        self.cpu0=time.process_time()
        t=time.perf_counter()
        before={k:v['designs'] for k,v in self.rc.counts.items()}
        mode=job['mode']
        require((idx==0 and mode=='metadata') or (idx>0 and mode=='descriptor_search'),'task order')
        fun=self.worker._handle_metadata if idx==0 else self.worker._handle_descriptor_search
        out=self.worker._json_ready(fun(job['payload']))
        rec=self.rc.sync()
        counts={k:v['designs']-before.get(k,0) for k,v in self.rc.counts.items()}
        bill=dict(index=idx,cpu=time.process_time()-self.cpu0,wall=time.perf_counter()-t,gpu_counts=counts)
        if idx:
            n=out['evaluations_used']
            g=out['post_optimization_gradient_evaluations_used']
            f=sum(v for k,v in counts.items() if not k.startswith('gradient'))
            post=int(job['payload']['enable_post_optimization'])
            require(not self.pending and n==self.count,'author N mismatch')
            require(g==counts.get('gradient_free',0),'author G mismatch')
            require(n+1+3*post+2*g<=f<=n+1+4*post+2*g,f'actual forward count {n} {g} {f}')
            bill.update(n=n,grad=g,forward=f,proposals=self.fingerprint.hexdigest(),
                        packets=self.calls,vmap_wall=self.packet_time)
            if self.tape:
                with paths['output'].with_suffix('.npz').open('wb') as stream:
                    np.savez_compressed(stream,trace=np.asarray(self.record))
        else:
            require(sum(counts.values())==1,'metadata')
        return out,bill


def install(runner,author,ident):
    class Resident(runner.LDGEAWorkerExecutor):
        def run_jobs(self,jobs):
            results=[]
            require(self.max_workers==1,'one CUDA context')
            journal=hasattr(author.rc,'open_group')
            if journal:author.rc.open_group(self._next_job_index,len(jobs),self.workdir)
            if jobs and author.mode=='cohort' and jobs[0]['mode']=='descriptor_search':
                from gpu_cohort import cohort
                results=cohort(self,jobs,author,ident)
                if journal:author.rc.commit()
                return results
            for job in jobs:
                idx=self._next_job_index
                self._next_job_index+=1
                base=self.workdir/f'job_{idx:05d}'
                paths={k:base.with_suffix('.'+s) for k,s in (
                   ('input','in.json'),('output','out.json'),('stderr','stderr.log'),('stdout','stdout.log'))}
                for k in ('stderr','stdout'):paths[k].touch()
                src=paths['input']
                text=json.dumps(job,indent=2,sort_keys=True)+'\n'
                if src.exists():require(src.read_text()==text,'job mismatch')
                else:src.write_text(text)
                out=paths['output']
                ticket=base.with_suffix('.receipt.json')
                if ticket.exists():
                    bill=read(ticket)
                    require(bill['id']==ident and bill['in_hash']==digest(src) and bill['out_hash']==digest(out),
                            'unverified reuse')
                    result=read(out)
                    reused=True
                else:
                    result,bill=author.call(idx,job,paths)
                    # Preserve upstream JSON formatting and allow its optional NaN metadata.
                    tmp=out.with_suffix('.partial')
                    author.worker._write_payload(tmp,result)
                    tmp.replace(out)
                    bill.update(id=ident,in_hash=digest(src),out_hash=digest(out))
                    save(ticket,bill)
                    reused=False
                result.update({f'_executor_{k}_path':str(v) for k,v in paths.items()})
                result['_executor_job_index']=idx
                results.append(result)
                print('job',idx,'N',bill.get('n',0),'G',bill.get('grad',0),'wall',round(bill['wall'],3),'reuse',reused,flush=True)
            if journal:author.rc.commit()
            return results
    runner.LDGEAWorkerExecutor=Resident

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--mode',choices=['smoke','pair','full'],required=True)
    ap.add_argument('--seed',type=int,default=20260415)
    ap.add_argument('--dispatch',choices=['serial','vmap','cohort'],default='serial')
    ap.add_argument('--tape',action='store_true')
    ap.add_argument('--journal',action='store_true',help='commit each generation and checkpoint every physical GPU call')
    ap.add_argument('--continue-from',type=Path,help='prior supervised journal segment, same device and launch')
    ap.add_argument('--test-interrupt',type=int,help='qualification only, stop after this number of actual GPU dispatches')
    ap.add_argument('--gens',type=int,default=None,help='explicitly shortened outer budget, not official full run')
    ap.add_argument('--cap',type=int,default=None,help='alternate inner budget for a labelled pilot')
    args=ap.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    dest=args.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    opts=cli(args.mode,args.seed,1)
    if args.gens or args.cap:
        require(args.mode=='full' and args.gens and 1<=args.gens<=10,'label shortened run')
        cap=args.cap or 100000
        require(1<=cap<=100000,'cap')
        opts[opts.index('--bipop-max-evals-per-descriptor')+1]=str(cap)
        opts[opts.index('--max-evals')+1]=str(cap*25*args.gens)
    versions=precheck(Path(os.environ['LDG']),sys.executable)
    experiment,runner,worker=load_release()
    require(args.journal or (args.continue_from is None and args.test_interrupt is None),'journal required')
    if args.journal:
        from gpu_journal import Journal
        require(args.dispatch=='cohort' and not args.tape,'journal mode')
        require(args.test_interrupt is None or (args.mode=='pair' and args.test_interrupt>=1),'test-only interrupt')
        rc=Journal(dest,args.continue_from,args.test_interrupt)
    else:rc=Receipt(dest)
    info=dict(upstream=UPSTREAM,device=rc.meta,versions=versions,options=opts,dispatch=args.dispatch,tape=args.tape,
              mode=args.mode,shortened=args.gens is not None,affinity=sorted(os.sched_getaffinity(0)),
              driver=fingerprint([__file__,'gpu_runtime.py','ldg_cli.py']))
    if args.dispatch=='cohort':
        from importlib.metadata import version
        info['driver'].update(fingerprint(['gpu_cohort.py']))
        info['versions']['greenlet']=version('greenlet')
    if args.journal:
        info['driver'].update(fingerprint(['gpu_journal.py']))
        info['journal']=1
    stamp=dest/'launch.json'
    if stamp.exists():require(info==read(stamp),'CPU, device, code or budget mismatch')
    else:save(stamp,info)
    if args.journal:rc.arm(info)
    engine=Author(worker,rc,args.dispatch,args.tape)
    install(runner,engine,hashfile(info))
    sys.argv=[experiment.__file__,'--output-dir',str(dest),*opts]
    experiment.main()
    rc.sync()
    if args.journal:rc.finalize()
    save(dest/'finished.json',dict(id=hashfile(info),complete=True))
if __name__=='__main__':main()

