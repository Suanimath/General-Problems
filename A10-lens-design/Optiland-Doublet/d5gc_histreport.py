"""Write a traceable methods table for a completed alternative-catalog replay."""
import json,sys
from pathlib import Path
def fmt(x,pattern='%.3f'):return '—'if x is None else pattern%x
def run(tag='d5gc_historic'):
    root=Path('runs/'+tag+'.json')
    raw=json.loads(root.read_bytes())
    other=raw['statistics']
    rows=raw['cases'];counts=raw['numbers']
    names={'spread_tight_78':'角差最小 78 对','spread_spacing_78':'角差等距取 78 对',
     'spread_largest_delta_78':'4° 内一阶差最大 78 对','spread_and_delta02_78':'4° 且一阶差超过 0.02 再取最小角差 78 对',
     'trad_78':'传统二级光谱最小 78 对','BK7_eta':'固定 BK7','SK2_eta':'固定 SK2',
     'SK2_fast':'固定 SK2 最大一阶差八对，F/2.5','BK7_trad35':'BK7 传统指标前 35 对','example':'FK54/KZFSN2'}
    lines=[];emit=lines.append
    emit('# 历史双片算例与缺失条件的敏感性')
    emit('')
    emit('依据 [Griffin 公开稿](https://ntrs.nasa.gov/citations/20000030675)、[历史表格复核](runs/d5gc_robb.json) 和[复演条件](D5GC_BENCHMARK.md)重建。原始 Schott 1996 材料表、78 个组合清单、完整 Zemax 处方和优化过程均未获得。下列数值只能用来评估对替代条件的敏感性。')
    emit('')
    emit('在 %d 个历史 Schott 玻璃中，按 Abbe 数降序排列的不同组合有 %d 对。满足 4° 角差条件的有 %d 对，另加一阶系数差门槛 0.03 后仍有 %d 对。'%(counts['glasses'],counts['ordered_high_v_first'],counts['within_4deg'],counts['within_4deg_by_min_delta']['0.03']))
    emit('')
    emit('拟合目标是近轴焦面上的三色全孔径 RMS。以同一焦面上的几何最大半径排序，单位为 μm。最后三列分别是角差、一阶色散系数差的绝对值和传统二级光谱指标相对最大半径的 Spearman 秩相关。有效数小于六时不算相关性。')
    emit('')
    emit('|筛选规则|有效/尝试|最小半径|中位数|最大半径|最优组合|角差|一阶差|传统指标|')
    emit('|---|---:|---:|---:|---:|---|---:|---:|---:|')
    for key,v in other.items():
        q=v.get('radius_um_quantiles',[None]*5);s=v.get('spearman_radius',{})
        emit('|%s|%d/%d|%s|%s|%s|%s|%s|%s|%s|'%(names[key],v['accepted'],v['attempts'],fmt(q[0]),fmt(q[2]),fmt(q[4]),v.get('best','—'),*[fmt(s.get(n))for n in ['angle','delta_eta1','traditional']]))
    emit('')
    e=next(v for v in rows if v['pair']=='FK54/KZFSN2')
    if e['best']:
        g=e['best']
        emit('FK54/KZFSN2 在假设焦距 100 mm、F/3.5、589 nm 近轴焦面下的轴上 RMS 为 %.5f μm，几何最大半径 %.5f μm，两端谱线近轴焦差为 %.5f μm。'%(g['rms_um'],g['max_radius_um'],g['fc_um']))
        emit('')
    emit('各筛选集合允许重叠。同焦比、同组合只计算一次。在 %d 个不同任务中，%d 个找到符合假设边界的正负光焦度双片。总计 %d 次射线目标调用，其中 %d 次失败，%d 次 Jacobian 请求，累计计算 %.3f 秒进程 CPU。原始数据和处方见[复演明细](%s)。'%(len(rows),raw['valid'],sum(r['trials']for r in rows),sum(r['bad']for r in rows),sum(r['gradient_calls']for r in rows),raw['total_cpu_s'],root))
    emit('')
    emit('未收敛或几何条件不通过的任务不能视作材料无解。不同子集有明显选择偏差。筛选指标与几何半径的相关性不具备独立统计样本的含义。')
    Path('D5GC_HISTORIC.md').write_text('\n'.join(lines)+'\n')
    print(lines[-3])
if __name__=='__main__':run(*sys.argv[1:])
