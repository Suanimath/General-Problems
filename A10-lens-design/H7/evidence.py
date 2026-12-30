"""On-device comparison. Every score is from a GPU audit, never v2.1.0."""
from o6host import cp,pulse
from pathlib import Path
import json
import os

def read(p):
    return json.loads(Path(p).read_bytes())
def choose(scores,status,baseline):
    x=cp.asarray(scores,dtype=cp.float64)
    ref=cp.asarray(baseline,dtype=cp.float64)
    good=cp.asarray(status,dtype=cp.float64)
    ok=cp.all((good==1.)&cp.isfinite(x)&(x>0.),axis=1)
    winner=cp.argmin(cp.where(ok,x[:,0],cp.inf))
    valid=cp.sum(ok)
    pulse()
    if not valid.item():return dict(passing_rows=0,winner=None)
    return dict(passing_rows=valid.item(),winner=int(winner.item()),
        scores=x[winner].get().tolist(),minus_reference=(x[winner]-ref).get().tolist(),
        beats_both_grids=bool(cp.all(x[winner]<ref).item()))
def wide(tag):
    from optics_lab.binding import edge_row
    strict=os.environ.get('OPTICS_LAB_ATTRIBUTION')=='1'
    base=read('runs/w6'+tag+'blank2.disk.json')
    if not base['independent_pass_with_fine_distortion']:raise ValueError('wide reference')
    if strict:
        from optics_lab.cli import Inputs,wide_evidence
        from optics_lab.contrast import attribute
        snapshots=Inputs()
        wide_evidence(snapshots,'models/w6blank2.optiland.json',base)
    labels=['grid256','grid512']
    ref=[base[k]['score'] for k in labels]
    pair={}
    for name in ('physical','hybrid'):
        stem='runs/w6'+tag+name
        disk=Path(stem+'.disk.json')
        edges=Path(stem+'.edge.json')
        if not disk.exists() or not edges.exists():
            pair[name]=dict(status='missing independent checks')
            continue
        s=read(disk)
        edge_report=read(edges)
        try:
            edge=edge_row(s,edge_report,legacy=not strict)
        except (KeyError,ValueError) as e:
            pair[name]=dict(status='mismatched independent checks',reason=str(e))
            continue
        ok=s['independent_pass_with_fine_distortion'] and edge['accepted'] is True
        if not ok:
            pair[name]=dict(status='failed independent checks')
            continue
        if strict:
            try:
                bound=wide_evidence(snapshots,'models/w6'+tag+name+'.optiland.json',s,edge_report)
                attribution=attribute(base,s)
            except (KeyError,ValueError) as e:
                pair[name]=dict(status='failed evidence binding',reason=str(e))
                continue
        pair[name]=choose([[s[k]['score'] for k in labels]],[[1,1]],ref)
        pair[name].update(throughput=[s[k]['min_mean_bulk_intensity'] for k in labels],
                   file=s['input'],glass=s['glass'],distortion=s['distortion'])
        if strict:
            pair[name].update(binding=bound,attribution=attribution)
    return dict(grids=labels,ref=ref,arms=pair)
def rms(tag):
    import r6gpu
    result=read('runs/r6'+tag+'.json')
    audit=r6gpu.module('r6gpu_audit.cu')
    model=read(result['source'])
    s,stop=r6gpu.exported(model,audit)
    ref=[r6gpu.check(audit,s,stop,model['score'],*g) for g in
         ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15))]
    if not all(row['cuda_checks_passed'] for row in ref):raise ValueError('RMS reference')
    base=[row['score'] for row in ref]
    pair={}
    for i,name in enumerate(result['rows']):
        rows=result['audit'][i::2]
        rec=choose([[x['score'] for x in row] for row in rows],
                   [[x['cuda_checks_passed'] for x in row] for row in rows],base)
        if rec['winner'] is not None:
            j=2*rec['winner']+i
            rec.update(row=j,glass=[result['catalog']['order'][int(k)] for k in result['chosen'][j][42:48]])
        pair[name]=rec
    return dict(grids=['16x64','32x128'],ref=base,arms=pair)
def doublet(tag):
    import d6gpu as d
    x=read('runs/d6gpu_'+tag+'.json')
    names,cat,ban,old,g,ids,slot,state,ref=d.inputs()
    refdata=d.archive_replay(g,slot,ref)
    base=[refdata[k][0]['score'] for k in ('16x64','32x128')]
    if not all(refdata[k][0]['passes_gpu_checks'] for k in ('16x64','32x128')):
        raise ValueError('doublet reference')
    pair={}
    for i,name in enumerate(x['groups']):
        idx=[j for j in range(len(x['final'])) if j//3%2==i]
        rows=[[x['final'][j][g] for g in ('grid16','grid32')] for j in idx]
        rec=choose([[v['score'] for v in row] for row in rows],
                   [[v['passes_gpu_checks'] for v in row] for row in rows],base)
        if rec['winner'] is not None:
            j=idx[rec['winner']]
            rec.update(row=j,glass=x['final'][j]['ids'],source=x['sources'][j//6])
        pair[name]=rec
    return dict(grids=['16x64','32x128'],ref=base,arms=pair,rows_can_repeat=True)
