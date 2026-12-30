"""Matched direct geometric and principal-plane lifts, CPU only."""
import numpy as np,sys,json,time,os
from pathlib import Path
from collections import Counter
from d5gc_match import (Arm,ARMS,KEYS,PLAN,FINAL,stat,check_runtime,inputs,digest,
    source_catalog,save,emit,structural,joint)
from d5gc_matchreport import run as report
from d5gc_readout import render
from d5gc_adaptive import lift
from d5gc_select import variants,Retarget
from d5gc_principalrace import add_cubic,Extension,NEW as principal
from d5_sagcoma import root_kernel
from base import G

# T/B refer exclusively to the pre-existing registered first cohort.
# L : same low-rank optical screening as LD, no quintic.
# D : add fixed-ABCD color-difference quintic.
# P : add principal cubic; Q : quadratic lift; Z : direct physical lift.
# F : hold both isolated powers on the tangent (exactly in Q/F lifts).
extra=['L','LZ','LQ','LZQ','LQF','LZQF','LZD','LQD','LZQD','LZQDP',
       'LE','LEZ','LEQ','LEZQ','LEZQD','LEZQDP','LEZQF']
for name in extra:
    assert name not in ARMS
    ARMS[name]=('joint',2 if 'E'in name else 0,'factor')
class Adaptive(Arm):
    def build(self,P):
        tic=stat()
        z=joint.seed(self.t,P)
        self.work['model_evaluations']+=4*len(P)
        if 'D'in self.arm:
            batch,stats=structural(self.t,P,'gc',z);self.work.update(stats)
        else:
            batch=[[(5,x.copy())]for x in z]
        if 'P'in self.arm:
            batch,stats=add_cubic(self.t,P,batch,z)
            self.work.update(stats)
        if 'Q'in self.arm or 'Z'in self.arm:
            branch='both'if 'ZQ'in self.arm else 'direct'if 'Z'in self.arm else 'conic'
            batch,stats=lift(self.t,P,batch,branch,'F'in self.arm)
            self.work.update(stats)
        self.phase['inverse']+=stat()-tic
        self.check()
        return batch

def run(tag='d5gc_conicpilot',keys='r3fit90172',seeds='89393',
        arms='T,B,BD,LD,L,LZ,LQ,LZQ,LQF,LZQF,LZD,LQD,LZQD,LZQDP,LED,LEZQD,P0,P1,Q0,Q1,PQ,PQD',
        size='64',cap='.35'):
    assert tag.startswith('d5gc_')
    keys=KEYS if keys=='all'else keys.split(',')
    seeds=list(map(int,seeds.split(',')))
    arms=arms.split(',');size=int(size);cap=float(cap)
    assert all(key in KEYS for key in keys)and len(set(keys))==len(keys)
    assert all(a in ARMS for a in arms)and len(set(arms))==len(arms)
    engine,boot=check_runtime()
    t=time.process_time();root_kernel(2,False);root_kernel(3,False)
    boot+=time.process_time()-t
    t=time.process_time();ids,ndvd=source_catalog();parse=time.process_time()-t
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    fp=folder/'config.json'
    model=next(l.split(':')[-1].strip()for l in Path('/proc/cpuinfo').read_text().splitlines()if l.startswith('model name'))
    files=inputs()
    for f in ['d5gc_principalrace.py','d5gc_principal.py','d5gc_reversal.py','d5gc_quadratic.py',
              'd5gc_adaptive.py','d5gc_conicrace.py','d5gc_select.py','d5gc_nopole.py']:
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
            hashes=set()
            for a in np.random.default_rng(seed+3729*j).permutation(arms).tolist():
                path=folder/('%s_%d_%s.npz'%(key,seed,a))
                if path.exists():
                    with np.load(path)as data:r=json.loads(str(data['log']))
                else:
                    worker=Adaptive if a in extra else Retarget if a in variants else Extension if a in principal else Arm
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
                    'conic',r['work'].get('conic_retained',0),'new',d.get('score'),d.get('ids'),
                    r['end'],round(r['cpu_s'],4),flush=True)
            assert len(hashes)==1
    save(Path('runs/'+tag+'.json'),dict(config=cfg,rows=history,common_compile_grid_s=boot,
         common_catalog_read_s=parse,wall_s_this_invocation=time.monotonic()-t0))
    report(tag,'1')
    render(tag)
    file=Path('D5GC_'+tag[5:].upper()+'.md')
    a=file.read_text().replace('d5gc_match.py '+tag,'d5gc_conicrace.py '+tag)
    lines=['## 二次与三次主面反解','',
      'L 沿用低秩选材，E 增加 GlassExpert 成对类别搜索，D 增加五次反解。Z 直接在表面功率和传播长度上走一步，Q 在主面观测量上推进后解二次式，F 约束两片孤立功率，P 额外求三次式。','',
      '|方法|物理步|物理步选中|二次方程|区间实根|代回通过|初筛通过|二次选中|三次选中|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in arms:
        if k not in extra:continue
        W=Counter()
        for row in history:
            if row['arm']==k:W.update(row['work'])
        def selected(j,m):return sum(W['seed_code_'+str(h)] for h in range(j,j+m))
        lines.append('|%s|%d|%d|%d|%d|%d|%d|%d|%d|'%(k,W['tangent_direct'],selected(30,3),W['conics'],
                    W['conic_real'],W['conic_regular'],W['conic_retained'],selected(40,3),selected(20,4)))
    if any(k in variants for k in arms):
        lines+=['','P0、Q0 分别为对每对材料回代原始三次、二次目标。P1、Q1 使用光线测得的修正目标。PQ 合并两个修正目标，PQD 另外增加五次反解。回代后实追、计入预算，没有匹配到材料的部分保持厚片二阶顺序。','',
            '|方法|三次方程|二次方程|低采样可追|低采样几何通过|匹配组合|使用三次|使用二次|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k in arms:
            if k not in variants:continue
            W=Counter()
            for row in history:
                if row['arm']==k:W.update(row['work'])
            lines.append('|%s|%d|%d|%d|%d|%d|%d|%d|'%(k,W['cubics'],W['conics'],W['transfer_ray_pass'],
               W['transfer_safe'],W['catalog_matches'],W['seed_code_51'],W['seed_code_52']))
    file.write_text(a+'\n'+'\n'.join(lines)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
