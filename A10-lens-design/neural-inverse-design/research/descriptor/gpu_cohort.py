"""Cooperative pycma asks for one LDG outer generation on a single GPU.

Only the score phase yields. A pycma run retains its own stack and random state.
Packing across jobs has no influence on generation order or hard evaluation caps.
The append-only checkpoint holds paid values plus hashes of their exact inputs.
"""
from collections import Counter,deque
import hashlib,struct,time,random,json,os
from pathlib import Path
import numpy as np
from greenlet import greenlet,getcurrent
from base_dg import require,read,save,UPSTREAM
from gpu_runtime import digest

class Tape:
    def __init__(self,path,ident):
        self.path=Path(path)
        self.file=self.path.open('r+b' if self.path.exists() else 'w+b',buffering=0)
        head=b'LDG-CUDA-v1\n'+ident.encode('ascii')+b'\n'
        chunk=self.file.read(len(head))
        if not chunk:self.file.write(head)
        else:require(chunk==head,'tape header')
        self.reused=0
        self.paid=0
        self.replayed=False

    def eval(self,x,g,keys,fn):
        n=len(x)
        h=hashlib.sha256(keys.tobytes())
        h.update(x.tobytes());h.update(g.tobytes())
        sig=struct.pack('<I',n)+h.digest()
        loc=self.file.tell()
        piece=self.file.read(len(sig)+n*8+32)
        if len(piece)==len(sig)+n*8+32:
            require(piece[:len(sig)]==sig,'tape candidate order')
            require(hashlib.sha256(piece[:-32]).digest()==piece[-32:],'tape corruption')
            self.reused+=n
            self.replayed=True
            return np.frombuffer(piece,dtype='<f8',offset=len(sig),count=n)
        # Truncate only a torn last write, never silently discard a complete record.
        if piece:
            require(piece[:min(len(piece),len(sig))]==sig[:len(piece)],'tape torn header mismatch')
            self.file.seek(loc);self.file.truncate()
        y=np.asarray(fn(x,g),dtype='<f8')
        require(y.shape==(n,),'one value per proposal')
        row=sig+y.tobytes()
        data=row+hashlib.sha256(row).digest()
        require(self.file.write(data)==len(data),'short checkpoint')
        self.paid+=n
        return y

    def close(self):
        require(not self.file.read(1),'unused checkpoint data')
        self.file.close()

class Slot:
    """Save process-global RNGs around a cooperative context switch."""
    def __init__(self,engine,fn,index):
        self.proc=greenlet(fn)
        self.index=index
        self.local={**engine.__dict__, 'pending':deque(), 'current':None}
        self.counts={}
        self.np=np.random.get_state()
        self.py=random.getstate()
        self.cpu=0.
        self.wall=0.
        self.queue=0

    def run(self,engine,*args):
        t=time.perf_counter();u=time.process_time()
        outside=engine.__dict__
        old=engine.rc.counts
        npstate=np.random.get_state();pystate=random.getstate()
        engine.__dict__=self.local
        engine.rc.counts=self.counts
        np.random.set_state(self.np);random.setstate(self.py)
        try:
            val=self.proc.switch(*args)
            if self.proc.dead:self.finished=val
            else:
                self.x,self.g=val
                self.delta=np.empty(len(self.x),dtype=float)
                self.i=0
        finally:
            self.np=np.random.get_state();self.py=random.getstate()
            np.random.set_state(npstate);random.setstate(pystate)
            engine.rc.counts=old
            engine.__dict__=outside
            self.cpu+=time.process_time()-u
            self.wall+=time.perf_counter()-t

# No hidden batch padding. Large blocks amortize launch latency on a shared card.
BLOCKS=(300,240,144,96,48,24,12,8,4,2,1)

def ask(engine,points):
    x=np.asarray(points,dtype=np.float64,order='C')
    ids=engine.ids
    values=getcurrent().parent.switch((x,ids))
    require(len(values)==len(x),'partial return')
    row=engine.rc.counts.setdefault('search_shared',dict(designs=0,packets=0))
    row['designs']+=len(x)
    row['packets']+=1
    engine.calls[len(x)]=engine.calls.get(len(x),0)+1
    return np.where(np.isfinite(values),values,engine.invalid).tolist()

def merge(target,source):
    for k,v in source.items():
        # search_shared is a logical allocation, already fully counted by search_vmap.
        if k=='search_shared':continue
        if k not in target:target[k]=dict(v)
        else:
            for d in ('designs','packets'):target[k][d]+=v[d]

def launch(engine,slots,tape,path):
    r=engine.rc
    # The release factory is shared by all tasks and has no mutable design.
    m=engine.get(enable_grad=False,enable_hessian=False,sensor_z_mode='paraxial_solve')
    f=engine.rc.wrap('search_vmap',m.factory.make_vmap_loss(),True)
    t=time.perf_counter();u=time.process_time()
    pending=deque()
    def advance(slot,*a):
        slot.run(engine,*a)
        if slot.proc.dead:
            merge(r.counts,slot.counts)
        else:pending.append(slot)
    for slot in slots:advance(slot)
    count=0;gpu=0.;batches=Counter();last=0.
    while pending:
        queued=sum(len(s.x)-s.i for s in pending)
        n=next(k for k in BLOCKS if k<=queued)
        x=np.empty((n,18));g=np.empty((n,6));keys=np.empty(n,dtype='<i4')
        used=[];off=0
        while off<n:
            s=pending[0];take=min(n-off,len(s.x)-s.i)
            x[off:off+take]=s.x[s.i:s.i+take]
            g[off:off+take]=s.g
            keys[off:off+take]=s.index
            used.append((s,off,take))
            off+=take;s.i+=take
            if s.i==len(s.x):pending.popleft()
        tt=time.perf_counter()
        ys=tape.eval(x,g,keys,f)
        gpu+=time.perf_counter()-tt
        batches[n]+=1
        count+=n
        for slot,off,take in used:
            slot.delta[slot.i-take:slot.i]=ys[off:off+take]
            if slot.i==len(slot.x):advance(slot,slot.delta)
        now=time.perf_counter()
        if now-last>30 or not pending:
            eta=None
            if all(hasattr(s,'budget') for s in slots):
                target=sum(s.budget for s in slots)
                eta=(now-t)*max(0.,target-count)/max(count,1)
            progress=dict(batch_values=count,queued=len(pending),new=tape.paid,reused=tape.reused,shapes=batches,
                       wall=now-t,cpu=time.process_time()-u,batch_wall=gpu,estimated_remaining_group_s=eta)
            save(path,progress)
            last=now
    require(count==tape.paid+tape.reused and count==sum(s.counts.get('search_shared',{}).get('designs',0)
                    for s in slots),'shared GPU accounting')
    tape.close()
    return progress

def cohort(executor,jobs,engine,ident):
    first=executor._next_job_index
    path=executor.workdir/f'group_{first:05d}'
    todo=[];indices=[];results={}
    for job in jobs:
        idx=executor._next_job_index
        executor._next_job_index+=1
        indices.append(idx)
        base=executor.workdir/f'job_{idx:05d}'
        paths={k:base.with_suffix('.'+s) for k,s in (
            ('input','in.json'),('output','out.json'),('stderr','stderr.log'),('stdout','stdout.log'))}
        for k in ('stderr','stdout'):paths[k].touch()
        src=paths['input']
        text=json.dumps(job,indent=2,sort_keys=True)+'\n'
        if src.exists():require(src.read_text()==text,'cohort job mismatch')
        else:src.write_text(text)
        todo.append((idx,job,paths,base.with_suffix('.receipt.json')))
    ledger=path.with_suffix('.done.json')
    complete=ledger.exists()
    if not complete:
        begin_monotonic=time.monotonic()
        t=time.perf_counter();u=time.process_time()
        before={k:v['designs'] for k,v in engine.rc.counts.items()}
        tape=Tape(path.with_suffix('.bin'),ident)
        slots=[Slot(engine,lambda j=j,p=p,k=k:engine.call(k,j,p),k) for k,j,p,_ in todo]
        for s,(_,job,_,_) in zip(slots,todo,strict=True):
            s.budget=int(job['payload']['maxfevals'])
        report=launch(engine,slots,tape,path.with_suffix('.live.json'))
        actual={k:v['designs']-before.get(k,0) for k,v in engine.rc.counts.items()}
        require(actual.get('search_vmap',0)==tape.paid,'vmap executions')
        for slot,(idx,job,paths,ticket) in zip(slots,todo,strict=True):
            result,bill=slot.finished
            out=paths['output']
            tmp=out.with_suffix('.partial')
            engine.worker._write_payload(tmp,result)
            tmp.replace(out)
            bill.update(id=ident,in_hash=digest(paths['input']),out_hash=digest(out),overlap=True,
                          controller_cpu=slot.cpu,controller_wall=slot.wall)
            save(ticket,bill)
        engine.rc.sync()
        save(ledger,dict(id=ident,indices=indices,start=begin_monotonic,end=time.monotonic(),tape_hash=digest(tape.path),actual=actual,progress=report,
                           wall=time.perf_counter()-t,cpu=time.process_time()-u))
    stamp=read(ledger)
    require(stamp['id']==ident and stamp['indices']==indices,'group identity')
    for idx,job,paths,ticket in todo:
        bill=read(ticket)
        require(bill['id']==ident and bill['in_hash']==digest(paths['input']) and
                bill['out_hash']==digest(paths['output']),'receipt mismatch')
        result=read(paths['output'])
        result.update({f'_executor_{k}_path':str(v) for k,v in paths.items()})
        result['_executor_job_index']=idx
        results[idx]=result
    print('cohort',indices[0],indices[-1],stamp['progress'],'reuse',complete,flush=True)
    return [results[i] for i in indices]

