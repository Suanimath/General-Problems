"""Extract a completed, independently billable cut of a longer author run.

This is an analysis of an observed prefix. Never create fake launcher records
or estimate prefix time by dividing the full run time. Reuse the signed group
records, rebuild the smaller archive from scratch and verify the complete
sequence of descriptor draws against a budget that ends exactly at the cut.
"""
from gpu_records import *
from collections import Counter
import csv

def archive(rows):
    win={}
    for v in rows:
        key=ident(v)
        if key not in win or v['after']['F']<win[key]['after']['F']:win[key]=v
    return list(win.values())

def audit_packets(receipt,rows):
    launch=hashfile(receipt['config'])
    bills=receipt['bills']
    require(receipt['config']['dispatch']=='cohort' and len(rows)==len(bills)-1,'bills')
    require(all(v['id']==launch and v['index']==j for j,v in enumerate(bills)),'job identity')
    for i,v in enumerate(rows,1):
        b=bills[i]
        require(v['index']==i and v['input_sha256']==b['in_hash'] and v['output_sha256']==b['out_hash'],'job digests')
        require(v['evaluations_used']==b['n'] and v['post_optimization_gradient_evaluations_used']==b['grad'],'job counts')
    measured=Counter(bills[0]['gpu_counts'])
    seen=[]
    for group in receipt['groups']:
        ids=group['indices']
        seen.extend(ids)
        p=group['progress']
        a=group['actual']
        require(group['id']==launch and p['reused']==0 and p['queued']==0,'complete group with no legacy replays')
        require(sum(v*int(k)for k,v in p['shapes'].items())==p['batch_values']==p['new']==a['search_vmap'],'packet sizes')
        expected=Counter()
        for i in ids:expected.update(bills[i]['gpu_counts'])
        expected['search_vmap']+=expected.pop('search_shared')
        require(expected==Counter(a),'slot counters versus group deltas')
        measured.update(a)
    require(seen==list(range(1,len(bills))),'group order')
    f=sum(v for k,v in measured.items() if not k.startswith('gradient'))
    g=sum(v for k,v in measured.items() if k.startswith('gradient'))
    require(f==1+sum(b['forward']for b in bills[1:]) and g==sum(b['grad']for b in bills[1:]),'scalar and gradient costs')
    return measured,f,g

def extract(src,dest,generations):
    require(not dest.exists(),'output already exists')
    orig=read(src/'records.json')
    hist=tables(src/'history.csv')
    receipt=read(src/'receipt.json')
    hw=read(src/'hardware_cost.json')
    validate(receipt['worker'],hw)
    full=verify(orig,hist,template_tol=1.e-13)
    measured,f,g=audit_packets(receipt,orig['records'])
    require(measured==Counter({k:x['designs']for k,x in receipt['worker']['counts'].items()}),'actual device counts')
    require(len(hist)==len(receipt['groups']) and 1<=generations<len(hist),'strict outer prefix')
    h=hist[:generations]
    s=orig['summary']
    count=int(h[-1]['descriptor_evaluations_used'])
    rows=orig['records'][:count]
    expense=job_cost(rows,True)
    budget=expense['calls']
    require(count==int(s['lambda'])*generations and budget==count*int(s['descriptor_optimizer_max_evals_per_descriptor']),
            'partial per-descriptor budget is not an exact full-generation cut')
    rec=dict(config=receipt['config'],groups=receipt['groups'][:generations],bills=receipt['bills'][:count+1])
    if rec['config'].get('journal'):
        require(hw['journal_summary']['proof']==sha(src/'settlement.json'),'parent GPU calls')
        rec['worker']=receipt['worker']
        dest.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src/'settlement.json',dest/'settlement.json')
    measured,f,g=audit_packets(rec,rows)
    winning=archive(rows)
    ids=[v['index'] for v in winning]
    # Strip all parent-only statistics. The signed configuration continues to
    # show the actual parent command; only this analysis has an earlier cut.
    shared=('method seed mu lambda alpha max_regenerations descriptor_workers evaluation_threads '
            'ablation_distribution inverse_curvatures post_optimization_enabled post_optimization_max_gradient_evals '
            'total_descriptor_cells baseline_loss').split()
    summary={k:s[k] for k in s if k in shared or k.startswith('descriptor_optimizer_')}
    summary.update({k:h[-1][k] for k in ('evaluations_used','descriptor_evaluations_used','archive_size','coverage',
                                       'best_objective','mean_objective','median_objective')})
    summary.update(max_evals=str(budget),post_optimization_gradient_evaluations_used=str(g))
    relation=dict(type='measured_prefix',groups=generations,
             parent_calls=full['cost']['calls'],parent_hashes={p:sha(src/p)for p in
                  ('receipt.json','history.csv','records.json','hardware_cost.json','checked.json')},
             group_cpu=sum(v['cpu']for v in rec['groups']),group_wall=sum(v['wall']for v in rec['groups']),
             sampled_hardware_scope='parent_run',launcher_scope='parent_run')
    new=dict(meta=orig['meta'],upstream=orig['upstream'],summary=summary,winners=ids,records=rows,cut=relation)
    checked=verify(new,h,template_tol=1.e-13)
    require(checked['cost']==expense and checked['generations']==full['generations'][:generations],'prefix verification')
    index=min(winning,key=lambda v:v['after']['F'])['index']
    require(checked['after']==rows[index-1]['after']['F'] and expense['jac']==g,'champion or cost mismatch')
    checked.update(template=orig['meta']['baseline_loss'],best_index=index,actual_forward=f,actual_gradient=g,
                forward_rays=f*FWD_RAYS,gradient_rays=g*FWD_RAYS,rect_forward=f*MASKED_RAYS,rect_gradient=g*MASKED_RAYS)
    rec.update(cut=relation,observed_designs=measured)
    save(dest/'records.json',new)
    save(dest/'checked.json',checked)
    save(dest/'champion.json',{'original':rows[index-1]['after']})
    save(dest/'receipt.json',rec)
    save(dest/'hardware_cost.json',dict(hw,scope='parent_run'))
    with (dest/'history.csv').open('w',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(h[0]))
        writer.writeheader()
        writer.writerows(h)
    require(verify(read(dest/'records.json'),tables(dest/'history.csv'),template_tol=1.e-13)['cost']==expense,'round trip')
    print('observed',checked['seed'],generations,budget,f,g,'champion',index,checked['after'])
    return new

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('src',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('generations',type=int)
    a=ap.parse_args()
    extract(a.src,a.dest,a.generations)

