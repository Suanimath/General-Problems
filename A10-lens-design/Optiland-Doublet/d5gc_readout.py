"""Emit the budget ledger and compact summaries from a verified run."""
from pathlib import Path
import csv,json,sys
from statistics import median
from d5gc_match import digest
def f(x):return '—'if x is None else '%.10f'%x
def render(tag,title=None):
    assert tag.startswith('d5gc_')
    raw=Path('runs/'+tag+'.json')
    q=json.loads(raw.read_bytes())
    src=Path('runs/'+tag+'_summary.json')
    a=json.loads(src.read_bytes());cfg=a['cfg']
    assert a['source']==digest(raw.read_bytes())
    count=len(a['rows'])
    grouped={(r['key'],r['arm']):r for r in a['rows']}
    total=len(q['rows'])
    assert count==len(cfg['keys'])*len(cfg['arms'])
    lines=[]
    emit=lines.append
    emit('# 双片选材的等预算对照')
    emit('')
    emit('[方法和局限](D5GC_BENCHMARK.md) · [逐组清单](%s) · [配对统计](%s) · [汇总 CSV](runs/%s_summary.csv)'%(raw,src,tag))
    emit('')
    emit('全部数值为本地模型复核。只有由未修改评价器另行读取并判定合格的 JSON 才能记为正式成绩。')
    emit('')
    emit('## 暴露与成本')
    emit('')
    emit('使用 %s，逻辑核 %s，CPU FP64。目录解析与原包名称核验后保留 %d 种真实材料。'%(cfg['hardware'],cfg['affinity'][0],cfg['catalog']))
    emit('每个片位 %d 种材料。每个方法、每个起点及种子各有 %.3f 秒进程 CPU 上限，外层种子为 %s。共运行 %d 组。'%(cfg['size'],cfg['seconds'],'、'.join(map(str,cfg['seeds'])),total))
    cost=sum(r['duration_s']for r in a['rows']);tail=sum(r['excluded_tail_s']for r in a['rows']);wall=sum(r['wall_s']for r in a['rows'])
    setup=json.loads(Path('runs/d5gc_source.json').read_bytes())['catalog']['cpu_s']
    emit('全部组实用 CPU %.4f 秒，含超时截断的尾部 %.4f 秒。各组墙钟时间合计 %.3f 秒。另计一次性、各组共享的目录核对 %.3f 秒，程序内读取目录 %.4f 秒，公共光瞳和内核准备 %.4f 秒。'%(cost,tail,wall,setup,q['common_catalog_read_s'],q['common_compile_grid_s']))
    emit('复核与汇总在预算外耗用 CPU %.3f 秒，结果不参与搜索。未记录的系统启动和解释器载入耗时没有计入算法预算。'%a['postprocess_s'])
    emit('')
    emit('|方法|CPU 秒|完整候选|16×64 通过|内部通过率|起追光线|追迹调用|失败调用|数值 Jacobian|模型 Jacobian|五次方程|实用反解种子|')
    emit('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for arm in cfg['arms']:
        rows=[r for r in a['rows']if r['arm']==arm]
        def v(k):return sum(r[k]for r in rows)
        emit('|%s|%.3f|%d|%d|%s|%d|%d|%d|%d|%d|%d|%d|'%(arm,v('duration_s'),v('completed'),v('valid16'),
             '%.1f%%'%(100*v('valid16')/v('completed'))if v('completed')else '—',
             v('rays'),v('calls'),v('failures'),v('gradient'),v('algebraic_gradient'),v('quintics'),v('inverse_retained')))
    emit('')
    emit('起追光线包含独立测量 G、C 响应的两平面追迹。失败调用包含在初始化阶段未能发出光线的光学失败。实用反解种子统计通过小光瞳竞争、实际开始局部优化的五次根。')
    emit('')
    emit('## 成绩分布')
    emit('')
    emit('每个方法按起点分别汇总。保留原状态后的分布反映有无实际进步。换料最好值只要求更换至少一片玻璃，并不保证过去未见该组合。表中胜出次数按内部成绩与起点锁定值直接比较。每个潜在最佳还须在固定像面通过 32×128 实追。')
    emit('')
    for k in cfg['keys']:
        emit('### %s · 起点 %s'%(k,f(a['reference'][k])))
        emit('')
        emit('|方法|获更换材料候选的种子|换料最好值|换料中位数|保留起点后 Q1|中位数|Q3|低于起点|同光线前缀中位数|')
        emit('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm in cfg['arms']:
            r=grouped[k,arm];x=r['quantiles_new']or [None]*5
            emit('|%s|%d/%d|%s|%s|%s|%s|%s|%d|%s|'%(arm,r['feasible_new_runs'],len(cfg['seeds']),
                f(x[0]),f(x[2]),*[f(y)for y in r['quantiles_best'][1:4]],r['wins'],f(r['quantiles_raybest'][2])))
        emit('')
        values=[a['ray_limits'][k+'_'+str(s)]for s in cfg['seeds']]
        emit('同光线前缀按各方法最后一个已完成候选的最小累计起追数截取，逐种子预算为 %s。'%('、'.join(map(str,values))))
        emit('')
        if a['effects'][k]['budget']:
            emit('在八个主要角点中分别对四个匹配差取平均，再对各个种子汇总。负号表示保留起点后的分数更低。')
            emit('')
            for lab,fx in zip(('厚片排序减传统排序','预筛后逐片搜索减逐对搜索','五次反解减原几何'),a['effects'][k]['budget'].values()):
                emit('- %s的中位差为 %.5g，逐种子为 %s。'%(lab,fx['aggregate_quantiles'][2],
                     '、'.join('%.4g'%v for v in fx['seed_average_differences'])))
            emit('')
    emit('## 事后独立复核')
    emit('')
    emit('按起点选至多三个不同的材料组合。使用独立笛卡尔球面追迹器检测三色全瞳及场间光学余量。历史列仅查 r3fit90 的 %d 对材料。'%a['prior_pairs'])
    emit('')
    emit('|起点|方法|种子|材料|16×64|32×128|G|C|畸变最大值|历史存在|通过内部复核|')
    emit('|---|---|---:|---|---:|---:|---:|---:|---:|---|---|')
    for r in a['audits']:
        m,n=r['cartesian']
        emit('|%s|%s|%d|%s|%.12f|%.12f|%.7f|%.7f|%.5f%%|%s|%s|'%(r['key'],r['arm'],r['seed'],
         ' 与 '.join(r['ids']),m['score'],n['score'],m['G'],m['C'],r['reference']['max_distortion_pct'],
         '是'if r['seen_r3fit90']else '否','是'if r['passed']else '否'))
    emit('')
    emit('## 复现')
    emit('')
    emit('按[运行环境](D5GC_BENCHMARK.md)先定义 doublet_budget_worker。目录准备只需一次。')
    emit('')
    emit('~~~bash')
    cmd='d5gc_match.py %s %s %s %s %d %s'%(tag,','.join(cfg['keys']),','.join(map(str,cfg['seeds'])),','.join(cfg['arms']),cfg['size'],cfg['seconds'])
    emit('doublet_budget_worker search '+cmd)
    emit('doublet_budget_worker checks d5gc_matchreport.py '+tag+' 1')
    emit('doublet_budget_worker tables d5gc_readout.py '+tag)
    emit('~~~')
    file=Path(title or ('D5GC_'+tag[5:].upper()+'.md'))
    assert file.name.startswith('D5GC')and file.parent==Path('.')
    file.write_text('\n'.join(lines)+'\n')
    fields=list(a['rows'][0])
    with Path('runs/'+tag+'_summary.csv').open('w')as fp:
        writer=csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        for r in a['rows']:
            writer.writerow({k:json.dumps(v)if isinstance(v,list)else v for k,v in r.items()})
    print(file,round(cost,3),total,'arms',len(cfg['arms']))
if __name__=='__main__':render(*sys.argv[1:])
