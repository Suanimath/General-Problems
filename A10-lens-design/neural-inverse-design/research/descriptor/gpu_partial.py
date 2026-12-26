"""Check paid full generations without a model, final result or finished receipt.

Does not export a search input or any design or score. It does not grant
eligibility for a finished run. Can also be run on its unaltered final archive.
"""
from gpu_prefix import archive,audit_packets
from gpu_records import *
from gpu_tape import verify_tape
from argparse import ArgumentParser

def confirm(src,count):
    config=read(src/'launch.json')
    args=config['options']
    require(config['dispatch']=='cohort' and config['upstream']==UPSTREAM and count>=1,'version')
    def option(k):return args[args.index('--'+k)+1]
    require('--ablation-distribution'not in args and '--inverse-curvatures' not in args and
            option('lens-topology')=='double-gauss','expected problem')
    jobs=int(option('lambda'))*count
    cap=int(option('bipop-max-evals-per-descriptor'))
    budget=jobs*cap
    require(budget<=int(option('max-evals')),'beyond budget')
    # Only the setting that terminates the outer process changes when
    # reconstructing the independently drawn, completed part of the trajectory.
    settings={k:option(k.replace('_','-'))for k in ['seed','mu','lambda','alpha','max_regenerations']}
    settings.update(descriptor_optimizer_max_evals_per_descriptor=str(cap),max_evals=str(budget),
           inverse_curvatures='False',ablation_distribution='False')
    dp=locate(src,'subprocess_io');h=tables(locate(src,'history.csv'))[:count]
    require(len(h)==count,'partial history')
    groups=sorted(dp.glob('group_*.done.json'))[:count]
    require(len(groups)==count,'partial receipt')
    stamps=[read(p)for p in groups]
    tapes=[verify_tape(g.with_name(g.name.split('.')[0]+'.bin'),s,config)for g,s in zip(groups,stamps)]
    bills=[];rows=[]
    for i in range(jobs+1):
        ip=dp/f'job_{i:05d}.in.json'
        op=dp/f'job_{i:05d}.out.json'
        t=read(dp/f'job_{i:05d}.receipt.json')
        require(sha(ip)==t['in_hash'] and sha(op)==t['out_hash'],'changed job')
        bills.append(t)
        if not i:meta=read(op)
        else:
            r=read_one(ip)
            r['generation']=(i-1)//int(option('lambda'))
            rows.append(r)
    receipt=dict(config=config,bills=bills,groups=stamps)
    details,f,g=audit_packets(receipt,rows)
    proof=verify(dict(summary=settings,upstream=UPSTREAM,meta=meta,records=rows,
             winners=[r['index']for r in archive(rows)]),h,template_tol=1.e-13)
    fixed=proof['cost']
    require(fixed['forward_min']<=f<=fixed['forward_max'] and g==fixed['jac'] and
            fixed['calls']==budget and all(r['evaluations_used']==cap for r in rows),'counts')
    return dict(source_group_count=count,official_finished_receipt_checked=False,
         original_target=int(option('max-evals')),launch=hashfile(config),seed=int(option('seed')),
         settings=settings,task_count=jobs,search=budget,forward=f,gradients=g,
         batch_values=sum(t['values']for t in tapes),batches=sum(t['packets']for t in tapes),
         replay=sum(t['reused']for t in tapes),device_counts=details,packet_checks=tapes,
         history_content=encode_hash(h),jobs_ledger=encode_hash(bills),group_content=encode_hash(stamps),
         worker_cpu=sum(t['cpu']for t in stamps),worker_wall=sum(t['wall']for t in stamps),
         observed_batch_wall=sum(t['progress']['batch_wall']for t in stamps),
         draws_seeds_budget_updates_and_archive_verified=True)

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('generations',type=int)
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    result=confirm(a.folder,a.generations)
    if a.output:
        if a.output.exists():require(read(a.output)==result,'observation changed')
        else:save(a.output,result)
    print('paid generation check',*(result[k]for k in ('seed','task_count','search','forward','gradients','batches','replay')))

