"""Per-call, crash-safe continuation for the one-device LDG-EA runner.

Every generation is a transaction. Completed groups retain their original
receipts and binary value tape. Until then a rolling file holds *every* CUDA
output, including singletons and gradients. Only a supervised, cooperative
exit can be resumed. Recreate controller state by exact input replay. No
restart gets a fresh optical allowance and no cached row is billed twice.
"""
import hashlib,json,os,shutil,signal,struct,time
from functools import wraps
from collections import Counter
from pathlib import Path
import numpy as np
from base_dg import require,read,save
from gpu_runtime import Receipt,digest

def sig(tag,args,kwargs):
    h=hashlib.sha256(tag.encode())
    h.update(repr((len(args),sorted(kwargs))).encode())
    def take(x):
        if isinstance(x,(tuple,list)):
            h.update(repr((type(x).__name__,len(x))).encode())
            for y in x:take(y)
        elif x is None:h.update(b'None')
        else:
            a=np.asarray(x)
            require(a.dtype.kind in 'iufb','unexpected TPU/host argument')
            h.update(repr((a.shape,a.dtype.str)).encode())
            h.update(a.tobytes())
    for x in args:take(x)
    for name in sorted(kwargs):take(kwargs[name])
    return h.digest()

def root(guard):
    return Path(guard).resolve()

def amount(counts):
    return Counter({k:v['designs'] for k,v in counts.items()})

def io(guard):
    q=list(guard.glob('logs/*/*/*/subprocess_io'))
    require(len(q)==1,'unique executor')
    return q[0]

def committed(guard,index):
    return guard/f'commit_{index:05d}.json'

def rolling(guard,index):
    return guard/f'values_{index:05d}.part'

def proof(guard,index):
    return guard/f'paid_{index:05d}.jsonl'

def ident_files(index,jobs):
    result=[]
    if index:result.extend([f'group_{index:05d}.done.json',f'group_{index:05d}.bin'])
    for j in range(index,index+jobs):
        result.extend(f'job_{j:05d}.'+ext for ext in ('in.json','out.json','receipt.json'))
    return result

def transfer(a,b,sha):
    require(not b.exists() and digest(a)==sha,'immutable source')
    if a.suffix=='.bin' and a.stat().st_dev==b.parent.stat().st_dev:
        # Tape only read for a group whose done receipt has been validated.
        os.link(a,b)
    else:shutil.copyfile(a,b)
    require(digest(b)==sha,'checkpoint transfer')

def parent_info(p,launch):
    from gpu_records import resources
    stop=read(p/'journal_stop.json')
    usage=resources(p)
    gpu=read(p/'gpu.json')
    require(read(p/'launch.json')==launch and stop['launch']==digest(p/'launch.json'),'same source and seed')
    require(usage['active'] and usage['used']['status']==75 and usage['used']['pid']==stop['pid']==gpu['pid'] and
            usage['hardware']['affinity']==launch['affinity'] and usage['hardware']['uuid']==gpu['uuid'] and
            all(gpu[k]==v for k,v in launch['device'].items()),'supervised segment and CUDA device')
    require(usage['used']['reason'] in (None,'memory','cooling timeout','sustained shared high GPU load',
        'system storage','experiment storage','GPU temperature'),'unexpected recovery cause')
    return dict(group=p.name,stop=stop,used=usage['used'],active=usage['active'],
             hashes={f:digest(p/f)for f in ['usage.json','gpu.json','telemetry.jsonl','hardware.json','journal_stop.json']})

class Journal(Receipt):
    def __init__(self,folder,previous=None,cut=None):
        self.own=Counter()
        self.restored=Counter()
        self.physical=0
        self.cut=cut
        self.stream=None
        self.locked=False
        self.stop=False
        self.parents=[]
        self.previous=root(previous) if previous else None
        self.index=None
        super().__init__(root(folder))
        require(not list(self.dir.glob('commit_*')) and not (self.dir/'launch.json').exists(),'fresh segment')

    def arm(self,launch):
        self.launch=launch
        self.signature=digest(self.dir/'launch.json')
        if self.previous:
            require(self.previous.parent==self.dir.parent and self.previous!=self.dir,'sibling jobs only')
            old=read(self.previous/'journal_begin.json')
            parent=parent_info(self.previous,launch)
            require(parent['stop']['parent_hash']==digest(self.previous/'journal_begin.json'),'lineage')
            self.parents=old['parents']+[parent]
            require(len({p['group'] for p in self.parents})==len(self.parents),'distinct segments')
        start=self.dir/'journal_begin.json'
        save(start,dict(device=self.meta,pid=os.getpid(),parents=self.parents,launch=self.signature))
        self.begin_sha=digest(start)
        signal.signal(signal.SIGTERM,self.interrupt)

    def interrupt(self,signum,frame):
        self.stop=True
        if not self.locked:self.suspend()

    def suspend(self):
        self.locked=True
        # Python handles SIGTERM on the main thread. Never return control to
        # the optimizer before a synchronized output is fully journalled.
        current=None
        if self.stream is not None and not self.stream.closed:
            self.stream.flush()
            current=dict(index=self.index,sha=digest(rolling(self.dir,self.index)))
        save(self.dir/'journal_stop.json',dict(pid=os.getpid(),issued=self.own,transfers=self.restored,
            physical_packets=self.physical,launch=self.signature,parent_hash=self.begin_sha,
            current=current,reason='test'if self.cut else 'supervisor'))
        os._exit(75)

    def open_group(self,index,size,work):
        self.locked=True
        self.index=index;self.size=size;self.work=Path(work)
        self.skipped=False;self.replayed=Counter()
        self.original_replay=0
        self.from_parent=False
        self.fresh_t=None
        self.last_t=None
        self.n=0
        self.born=time.monotonic()
        self.lineage=Counter()
        self.replayed_rows=0
        self.previous_counts=amount(self.counts)
        if self.previous and committed(self.previous,index).exists():
            m=read(committed(self.previous,index))
            require(m['index']==index and m['launch']==self.signature and
              m['jobs']==size and set(m['files'])==set(ident_files(index,size)),'verified block')
            for name,sha in m['files'].items():transfer(io(self.previous)/name,self.work/name,sha)
            transfer(proof(self.previous,index),proof(self.dir,index),m['proof'])
            self.counts=m['cumulative']
            self.marker=m
            self.skipped=True
        else:
            path=rolling(self.dir,index)
            prior=self.parents[-1]['stop']['current'] if self.previous else None
            if prior and index==prior['index']:
                transfer(rolling(self.previous,index),path,prior['sha'])
                self.original_replay=path.stat().st_size
                self.from_parent=True
            # No silent truncation. Validate every input before consuming a byte.
            self.stream=path.open('r+b' if self.from_parent else 'x+b',buffering=0)
            self.origins=proof(self.dir,index).open('x')
        self.locked=False
        if self.stop:self.suspend()

    def wrap(self,tag,fn,batch=False):
        @wraps(fn)
        def run(*args,**kwargs):
            require(not self.skipped and self.stream is not None,'journal boundary')
            self.locked=True
            code=sig(tag,args,kwargs)
            j=self.stream
            if j.tell()<self.original_replay:
                import jax
                nbytes=struct.unpack('<I',j.read(4))[0]
                require(0<nbytes<=8192,'record size')
                body=j.read(nbytes)
                require(len(body)==nbytes and body[:32]==code and
                        hashlib.sha256(body).digest()==j.read(32),'paid CUDA input or output changed')
                owner,count,rank=struct.unpack_from('<iii',body,32)
                require(rank in (0,1) and count>0,'output shape')
                vec=np.frombuffer(body,offset=44,dtype='<f8')
                a=vec.reshape((-1,) if rank else ())
                require(count==(len(a) if batch else 1),'replay length')
                out=self.check(tag,jax.device_put(a,self.device),count)
                self.replayed[tag]+=count;self.restored[tag]+=count
                self.replayed_rows+=1
                self.last_t=(time.monotonic(),time.process_time())
            else:
                if self.fresh_t is None:self.fresh_t=(time.monotonic(),time.process_time())
                y=fn(*args,**kwargs)
                count=len(y) if batch else 1
                out=self.check(tag,y,count)
                a=np.asarray(out)
                require(a.ndim in (0,1) and a.dtype==np.float64 and a.size>0,'loss shape')
                owner=os.getpid()
                body=code+struct.pack('<iii',owner,count,a.ndim)+a.tobytes()
                row=struct.pack('<I',len(body))+body+hashlib.sha256(body).digest()
                require(j.write(row)==len(row),'journal write')
                self.own[tag]+=count
                self.physical+=1
            self.n+=1
            # Keep scalar and derivative values. Group vector scores have
            # already been preserved by the runner's separate batch file.
            self.origins.write(json.dumps([owner,tag,count,code.hex(),hashlib.sha256(body[44:]).hexdigest(),
                None if batch else a.tolist()],separators=(',',':'))+'\n')
            self.lineage[(owner,tag)]+=count
            self.locked=False
            if self.stop or (self.cut is not None and self.physical>=self.cut):self.suspend()
            return out
        return run

    def commit(self):
        self.locked=True
        k=self.index
        if self.skipped:
            save(committed(self.dir,k),self.marker)
        else:
            require(self.stream.tell()>=self.original_replay and not self.stream.read(1),'unconsumed paid sequence')
            self.stream.close()
            self.origins.close()
            total=Counter()
            for (pid,tag),v in self.lineage.items():total[tag]+=v
            change=amount(self.counts)
            change.subtract(self.previous_counts)
            require(change==total,'per-group CUDA accounting')
            if k and self.replayed_rows:
                path=self.work/f'group_{k:05d}.done.json'
                g=read(path)
                # The controller re-created this group. Do not credit the
                # alternative optimizer with *any* of the replay wall or CPU
                # time, or any earlier interrupted time in the same group.
                t,u=self.fresh_t if self.fresh_t is not None else (g['end'],time.process_time())
                g['reconstruction']=dict(observed={s:g[s]for s in ('start','wall','cpu')},
                      cached=self.replayed,transfers=self.replayed_rows,
                      allowance='current segment only, strictly after controller replay')
                g.update(start=t,wall=max(0.,g['end']-t),cpu=max(0.,time.process_time()-u-.005))
                save(path,g)
            record=dict(index=k,launch=self.signature,jobs=self.size,packets=self.n,
                restored=self.replayed,transfers=self.replayed_rows,
                proof=digest(proof(self.dir,k)),cumulative=self.counts,
                issued_by=[[pid,tag,v] for (pid,tag),v in sorted(self.lineage.items())],
                files={name:digest(self.work/name) for name in ident_files(k,self.size)})
            save(committed(self.dir,k),record)
            # Superseded rolling replay cache only. Proof, all scalar outputs
            # and the complete vector value tape persist after a commit.
            rolling(self.dir,k).unlink()
            self.stream=None
        self.locked=False
        if self.stop:self.suspend()

    def finalize(self):
        total=Counter(self.own)
        for q in self.parents:total.update(q['stop']['issued'])
        require(total==amount(self.counts),'every logical row has exactly one GPU issuance')
        save(self.dir/'journal.json',dict(launch=self.signature,pid=os.getpid(),parent_hash=self.begin_sha,
              current=self.own,physical_packets=self.physical,transfers=self.restored,combined=total,
              commits={p.name:digest(p)for p in sorted(self.dir.glob('commit_*.json'))}))

