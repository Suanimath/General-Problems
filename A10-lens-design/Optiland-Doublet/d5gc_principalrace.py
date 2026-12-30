"""A separate registered cohort for cubic principal-plane proposals.

No changes to the original 27-arm protocol. Each new arm shares the same
CPU clock, exact trace objects, fitting plan and acceptance checks.
"""
import numpy as np,sys,json,time,os
from pathlib import Path
from collections import Counter
from d5gc_match import (Arm,ARMS,KEYS,PLAN,FINAL,stat,check_runtime,inputs,digest,
    source_catalog,save,emit,structural,joint)
from d5gc_matchreport import run as report
from d5gc_readout import render
from d5gc_principal import direct,solve,target
import d5gc_reversal as reversal
from base import G,names
NEW={'BP':('buch',0,'gc'),'BDP':('buch',0,'gc'),
     'LP':('joint',0,'factor'),'LDP':('joint',0,'factor'),
     'XXP':('mixed',0,'gc'),'XXDP':('mixed',0,'gc'),
     'XXEP':('mixed',4,'gc'),'XXEDP':('mixed',4,'gc'),
     'SF':('ge',0,'raw'),'SFD':('ge',0,'gc')}
ARMS.update(NEW)
def add_cubic(t,P,batch,seeds):
    G0=t['G']+t['C']
    step=np.linalg.solve(G0[1:,1:],-G0[1:,0])
    goal=target(t,step)
    L=G[P]
    S=direct(seeds,L)[0]
    alpha=np.array([0.,.25,.65,1.])
    row=np.tile(np.arange(len(P)),len(alpha))
    u=np.repeat(alpha,len(P))[:,None]
    targets=S[row]*(1.-u)+goal[None]*u
    f=np.full(len(row),t['f'])
    k,j,root,x,info=solve(L[row],targets,f)
    stat0=Counter(cubics=info['cubics'],cubic_roots=info['roots'],cubic_regular=info['regular'],
            cubic_retained=info['retained'],cubic_pairs=len(np.unique(row[k])))
    for b,h in enumerate(k):
        index=row[h];code=int(h//len(P))+20
        # Exact anchor reproduction should not be counted as a distinct seed.
        if np.max(abs(x[b,:6]-seeds[index,:6])/(1.+abs(seeds[index,:6])))<1.e-8:
            stat0['cubic_identical']+=1
            continue
        batch[index].append((code,x[b].copy()))
    return batch,stat0
class Extension(Arm):
    def begin(self):
        super().begin()
        if self.arm not in ('SF','SFD'):return
        init=stat()
        i,j=self.groups
        P=np.column_stack([np.repeat(i,len(j)),np.tile(j,len(i))])
        values=[]
        for k in range(0,len(P),4096):
            values.append(reversal.score(P[k:k+4096],self.t['f']))
        self.P=P[np.argsort(np.concatenate(values),kind='stable')]
        self.work['ranked_pairs']=len(P)
        self.phase['ranking']+=stat()-init
        self.ranked_ns=stat()-self.start
        self.check()
    def build(self,P):
        if self.arm not in NEW or self.arm in ('SF','SFD'):return super().build(P)
        tic=stat()
        z=None
        if self.probe:
            z=np.array([self.prepared[tuple(p)]for p in P])
        elif self.chooser=='joint':
            z=joint.seed(self.t,P)
            self.work['model_evaluations']+=4*len(P)
        if 'D'in self.arm:
            batch,stats=structural(self.t,P,'gc',z);self.work.update(stats)
        elif z is None:
            batch,stats=structural(self.t,P,'dline');self.work.update(stats)
        else:batch=[[(5,x.copy())]for x in z]
        starts=np.array([rows[0][1]for rows in batch])
        batch,stats=add_cubic(self.t,P,batch,starts)
        self.work.update(stats)
        self.phase['inverse']+=stat()-tic
        self.check()
        return batch

def execute(tag='d5gc_principalpilot',keys='r3fit90172',seeds='89393',
            arms='S,SF,SD,SFD,BD,BP,BDP,LD,LP,LDP,XXD,XXP,XXDP,XXED,XXEP,XXEDP',size='64',cap='.35'):
    assert tag.startswith('d5gc_')
    engine,boot=check_runtime()
    from d5_sagcoma import root_kernel
    extra=time.process_time();root_kernel(3,False)
    boot+=time.process_time()-extra
    start=time.process_time();ids,ndvd=source_catalog()
    parse=time.process_time()-start
    keys=KEYS if keys=='all'else keys.split(',')
    seeds=[int(s)for s in seeds.split(',')]
    arms=arms.split(',');size=int(size);cap=float(cap)
    assert len(set(arms))==len(arms) and all(a in ARMS for a in arms)
    assert len(set(keys))==len(keys) and all(k in KEYS for k in keys)
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    fp=folder/'config.json'
    model=next(l.split(':')[-1].strip()for l in Path('/proc/cpuinfo').read_text().splitlines()if l.startswith('model name'))
    files=inputs()
    for f in ['d5gc_principalrace.py','d5gc_principal.py','d5gc_reversal.py']:
        files[f]=digest(Path(f).read_bytes())
    cfg=dict(tag=tag,hardware=model,affinity=list(os.sched_getaffinity(0)),engine=engine,inputs=files,
      keys=keys,seeds=seeds,arms=arms,size=size,seconds=cap,objective=FINAL,plan=PLAN,catalog=len(ids),
      columns=['i0','i1','code','penalized','score16','valid16','cpu_ns','trace_calls','total_rays',
               'rays_finished','jacobians_started','selected32','score32_if_selected'])
    if not fp.exists():save(fp,cfg)
    else:assert json.loads(fp.read_bytes())==json.loads(emit(cfg))
    t0=time.monotonic();history=[]
    for j,key in enumerate(keys):
        for seed in seeds:
            rng=np.random.default_rng(seed+3729*j)
            hashes=set()
            for a in rng.permutation(arms).tolist():
                path=folder/('%s_%d_%s.npz'%(key,seed,a))
                if path.exists():
                    with np.load(path)as data:r=json.loads(str(data['log']))
                else:
                    worker=Extension if a in NEW else Arm
                    r,records,designs=worker(key,seed,a,ids,ndvd,size,cap).execute()
                    assert len(records)==len(designs)
                    tmp=path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,log=emit(r),records=records,z=designs)
                    tmp.replace(path)
                assert r['arm']==a and r['key']==key and seed==r['seed']
                hashes.add(r['universe_hash'])
                r['sha256']=digest(path.read_bytes());history.append(r)
                d=r['winners'].get('new',{})
                print(key,seed,a,'trials',r['work'].get('completed',0),'valid',r['work'].get('valid16',0),
                    'cubic',r['work'].get('cubic_retained',0),'new',d.get('score'),d.get('ids'),
                    r['end'],round(r['cpu_s'],4),flush=True)
            assert len(hashes)==1
    save(Path('runs/'+tag+'.json'),dict(config=cfg,rows=history,common_compile_grid_s=boot,
         common_catalog_read_s=parse,wall_s_this_invocation=time.monotonic()-t0))
    report(tag,'1')
    render(tag)
    file=Path('D5GC_'+tag[5:].upper()+'.md')
    a=file.read_text().replace('d5gc_match.py '+tag,'d5gc_principalrace.py '+tag)
    lines=['## 主面反解','',
      'P 表示回代[主面三次方程](D5GC_PRINCIPAL.md)。D 表示另加五次反解。SF 利用[排序反转判据](D5GC_REVERSAL.md)减少评价分离薄片模型时求五次方程的次数。','',
      '|方法|主面三次方程数|区间实根|代回通过|初步物理通过|与起点重合|实际选中|',
      '|---|---:|---:|---:|---:|---:|---:|']
    for k in arms:
        if k not in NEW or 'P'not in k:continue
        W=Counter()
        for row in history:
            if row['arm']==k:W.update(row['work'])
        lines.append('|%s|%d|%d|%d|%d|%d|%d|'%(k,W['cubics'],W['cubic_roots'],W['cubic_regular'],
               W['cubic_retained'],W['cubic_identical'],sum(W['seed_code_'+str(j)]for j in range(20,24))))
    file.write_text(a+'\n'+'\n'.join(lines)+'\n')
if __name__=='__main__':execute(*sys.argv[1:])
