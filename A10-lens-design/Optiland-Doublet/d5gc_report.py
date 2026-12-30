"""Re-assemble per-slot comparisons and check cost ledgers.
All read-only sources are hashed. Save only local d5gc_ and D5GC_ outputs.
"""
from pathlib import Path
import hashlib,sys,json
import numpy as np
def load(tag):return json.loads(Path('runs/'+tag+'.json').read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def shape(tag):
    desc=load(tag);src=desc['src'];plan=load(src);q=desc['quota']
    x=Path('models/'+tag+'.npz');u=Path('models/'+src+'.npz')
    assert sha(x)==desc['digest_model'] and sha(u)==desc['source']==plan['digest']
    a=np.load(x);z=np.load(u);r=a['source']
    assert np.array_equal(z['I'][r],a['I'])and np.array_equal(z['s'][r],a['s'])
    assert np.all(a['statistics'][:,:,5].sum(1)==desc['per_start'])
    assert len(r)==len(desc['ranked'])*q
    first=load('d5gc_bph0')['names']
    pool=load('d5gc_bphA')
    assert sha('models/d5gc_bphA.npz')==pool['digest']
    p=np.load('models/d5gc_bphA.npz')['I'][0]
    rows=[];calls=0;slotinfo={}
    for v in desc['ranked']:
        g=v['group'];mode=v['mode'];order=v['order'];slot=v['slot']
        s=np.flatnonzero(a['group']==g)
        assert len(s)==q and np.all(a['I'][s]==p[::(1-2*order)]) and np.all(a['s'][s]==slot)
        checks=v['checks'];sl=[k for k in checks if min(k['slack'],k['slack_dense'],k['slack_fixed'])>=0.]
        assert len(sl)==v['valid'] and v['evaluations']==q*desc['per_start']
        assert all(j['row']in s for j in checks)
        calls+=v['evaluations']
        slotinfo.setdefault((order,slot),[]).extend(sl)
        rows.extend(checks)
    for f,d,t in desc['manifest']:assert sha(f)==d
    pilot=[r['proposal_calls']for r in desc['ranked']]
    m=z['meta'][r];fold=np.minimum(abs(m[:,8]),abs(m[:,9]))
    return dict(tag=tag,src=src,pair=first,q=q,n=int(len(r)),groups=len(desc['ranked']),
        groups_original=len(plan['runs']),calls=calls,pilot=[min(pilot),max(pilot)],
        pilot_total=sum(t['counts'][-4]for t in plan['runs']),total_candidates=plan['total'],
        recovered=len(rows),valid=sum(map(len,slotinfo.values())),cpu=desc['total_cpu'],
        starts_A_gt_1=int((m[:,4]>1.).sum()),near_poles=int((fold<.0001).sum()),
        min_pole=float(fold.min()),min_angle=float(m[:,12].min()),max_mat=float(m[:,14].max()),
        max_equations=float(m[:,13].max()),per_arm=desc['per_arm'],
        max_full_delta=max(abs(r['dense']-r['score'])for r in rows),
        pool={f'{o},{s}':min(v,key=lambda a:a['dense'])if v else None for (o,s),v in slotinfo.items()})
def report(tag='d5gc_summary',parts='orderFit,aimFit,cplFit,expandFit'):
    suites=[shape('d5gc_'+s)for s in parts.split(',')]
    prior=load('d5gc_bphFit');prior2=load('d5gc_bphReal')
    calls=sum(r['calls']for r in prior['stages'])
    assert calls==len(prior2['checks'])*prior['per_start']==137280
    allcalls=calls+sum(s['calls']for s in suites)
    lines=['# 双片实验的预算和内光阑结果','',
      '使用固定 BPH5、D-ZPK1A-25 组合与反序组合。所有分数均由本地射线函数得到，含固定共同像距、一次共同像距最小二乘消元以及全瞳加密三项检查。表内最佳值按 32×128 加密结果排列。尚未经过原版反读的设计不列作合格纪录。','',
      '| 数据集 | 续优组数 / 提议组数 | 每组起点 | 每组预追迹数范围 | 续优调用总数 | 续优 CPU 秒数 | 原生检查通过 / 续优 |',
      '|---|---:|---:|---:|---:|---:|---:|',
      f'| [原片序矩阵扫描](runs/d5gc_bphFit.json) | 10 / 10 | 16 | 512 | {calls:,} | {prior["fit_cpu_seconds"]:.2f} | {sum(s["potential"]for s in prior2["summary"])} / 160 |']
    captions={'d5gc_orderFit':'正则矩阵与近折叠','d5gc_aimFit':'单波长精确近轴瞄准',
              'd5gc_cplFit':'双波长精确近轴瞄准','d5gc_expandFit':'扩束及宽域'}
    for s in suites:
        name=s['tag']
        lines.append(f'| [{captions[name]}](runs/{name}.json) | {s["groups"]} / {s["groups_original"]} | {s["q"]} | {s["pilot"][0]}–{s["pilot"][1]} | {s["calls"]:,} | {s["cpu"]:.2f} | {s["valid"]} / {s["n"]} |')
    lines.extend(['',f'合计 {allcalls:,} 次续优调用。首次每个起点 858 次，其他组每个起点 813 次。实际预追迹中，若可供评价的形状少于上限，则只评估已有形状。未凑满单组起点数的组不做这一步预算比较。CPU 时间仅统计续优程序保存在各分块里的进程时间，不含提议、终点评价及温控等待。','',
        '| 光阑 | BPH5 在前 | D-ZPK1A-25 在前 |',
        '|---|---:|---:|'])
    orderbest={}
    for slot,text in [(10,'前切平面'),(0,'前片前球面'),(1,'前片后球面'),(4,'空气隙内部平面'),(2,'后片前球面'),(3,'后片后球面'),(11,'后切平面')]:
        scores=[]
        for order in [0,1]:
            found=[]
            for s in suites:
                r=s['pool'].get(f'{order},{slot}')
                if r is not None:found.append(dict(source=s['tag'],**r))
            best=min(found,key=lambda r:r['dense'])if found else None
            orderbest[f'{order},{slot}']=best
            scores.append(f'[{best["dense"]:.12f}](models/{best["source"]}.npz)'if best else '无通过样本')
        lines.append(f'| {text} | {scores[0]} | {scores[1]} |')
    lines.extend(['','第二张表合并了多组起点，旨在展示各口径的搜索边界。同一列不同光阑的候选总数可能不相同。[逐行索引与初值分支统计](runs/'+tag+'.json)给出每个最低值的文件、零基行号、焦距以及最小余量。',''])
    output=dict(calls=allcalls,suites=suites,by_slot=orderbest)
    Path('runs/'+tag+'.json').write_text(json.dumps(output,indent=2)+'\n')
    Path('D5GC_RESULTS.md').write_text('\n'.join(lines))
    print('\n'.join(lines),flush=True)
if __name__=='__main__':report(*sys.argv[1:])
