"""Read-only decomposition of submitted CUDA pairs. No optimization.
Show discrete changes, aggregate resource ceilings and actual optical scores.
Tables by stage are retrospective. Author replay occurs after proposal search.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import csv
import numpy as np
from base_dg import read,save,require,catalog,DATA,CNAMES
from gpu_runtime import digest

def material(v):
    g,names=catalog()
    k=np.asarray(v['ids'])
    require(k.shape==(6,) and k.dtype.kind in 'iu' and k.min()>=0 and k.max()<len(g),'glass')
    return dict(ids=k,names=[names[q] for q in k],signs=''.join('+'if x>0. else '-'for x in v['q'][:10]))

def changed(x,y):
    i,j=np.asarray(x['ids']),np.asarray(y['ids'])
    u,v=np.asarray(x['q']),np.asarray(y['q'])
    g=catalog()[0]
    return dict(labels=int(np.sum(i!=j)),optical=int(np.any(g[i]!=g[j],axis=1).sum()),
           signs=int(np.sum(np.sign(u[:10])!=np.sign(v[:10]))))

def distance(v,items):
    q=[changed(v,u)for u in items]
    return dict(labels=min(t['labels'] for t in q),optical=min(t['optical']for t in q),signs=min(t['signs']for t in q),
          joint=min(t['signs']+t['optical'] for t in q))

def analyze(folder):
    pair=folder/'paired.json'
    p=read(pair);d=p['groups'];a=p['artifacts']
    orig,prefix,out=[DATA/d[y]for y in ('author','prefix','branch')]
    for key,file in (
             ('author_input',orig/'records.json'),('common',prefix/'first.json'),('caps',prefix/'limits.json'),
             ('joint_setup',out/'config.json'),('joint_cost',out/'original.json'),('joint_prescriptions',out/'candidates.json')):
        require(digest(file)==a[key],'changed '+key)
    for s,f in [('original',orig),('joint',out)]:
        require(digest(f/'champion.json')==p[s]['winner_sha'] and
                digest(f/'gpu_audit'/s/'verification.json')==p[s]['audit_sha'],'optical identity')
        require(abs(p[s]['F']-sum(p[s]['six'][k]for k in CNAMES))<1.e-10*max(1.,p[s]['F']),'six terms')
    A=read(orig/'records.json')['records']
    first=[v['after'] for v in A[:25]]
    require(first==[v['after'] for v in read(prefix/'first.json')['first']],'first 25')
    allA=[v['after']for v in A]
    basic=min(t['F']for t in first)
    allB=read(out/'candidates.json')
    run=read(out/'original.json');history=read(out/'search.json')
    count=Counter();steps={};best=basic
    oldbest=[]
    for k in range(0,len(A),25):
        h=A[k:k+25]
        oldbest.append(dict(generation=1+k//25,before=min(t['before']['F']for t in h),
           after=min(t['after']['F']for t in h),best=min(t['after']['F']for t in A[:k+25]),
           jac=sum(t['post_optimization_gradient_evaluations_used']for t in h)))
    table={v[0]:v[1]for v in run['scores']}
    trace=history['nominations']
    require([v['name']for v in trace]==list(table) and set(table)==set(allB),'nominee order')
    for r in trace:
        k=r['name'];stage=r['stage']
        score=read(out/'author'/(k+'.json'))
        require(score['F']==table[k] and all(score[u]==allB[k][u]for u in ('q','ids')),'author scalar')
        best=min(best,table[k])
        count[stage]+=1
        steps[stage]=dict(n=count[stage],best=best,last=k)
    require(best==run['F']==p['joint']['F'] and oldbest[-1]['best']==p['original']['F'],'published minima')
    progress=[x for x in history['exchange'] if 'a'in x.get('detail',{}) and 'b'in x['detail']]
    paired=sum(x['detail']['profile']['full']for x in progress)
    all_pairs=sum(v.get('algebraic',0)for k,v in run['spent']['by_stage'].items()if k.endswith('/pairs'))
    require(paired<=all_pairs,'screened groups')
    winner=run['best']
    focus_only=next((t for t in trace if t['name']==winner),None)
    actual=p['actual'];u=p['accounting']
    b=p['tests'];common=u['shared'];remaining=u['suffix']
    cpuf=common['cpu']+remaining['cpu']
    wall=common['active_wall']+remaining['active_wall']
    charge=dict(calls=[common['n']+b['calls'][0],common['n']+remaining['n']],
                cpu=[common['cpu']+b['cpu_with_build'][0],cpuf],
                wall=[common['active_wall']+b['wall_with_build'][0],wall],
                derivative_calls=[common['g']+b['gradients'][0],common['g']+remaining['g']])
    require(charge['calls'][1]==p['budget'] and charge['calls'][0]==actual['alternative_n'],'shared debit')
    tags=Counter(t['tag']for t in trace)
    return dict(key=folder.name,seed=p['seed'],budget=p['budget'],settings=p['settings'],paired_sha=digest(pair),
        old_generations=oldbest,first_F=basic,after_stage=steps,counts=tags,
        screened=all_pairs,reported_screened=paired,qp_calls_with_detail=sum(x['detail']['nqp']for x in progress),
        screens=len(progress),model_topk_count=sum(bool(x['detail']['verified_model_topk'])for x in progress),
        method_glasses=material(p['joint']),author_glasses=material(p['original']),
        vs_author_winner=changed(p['joint'],p['original']),joint_nearest_first=distance(p['joint'],first),
        joint_nearest_author=distance(p['joint'],allA),author_nearest_first=distance(p['original'],first),
        winner=winner,winner_tag=focus_only['tag'] if focus_only else 'common',charge=charge,
        resource_ratios={k:(x/y if y else None)for k,(x,y)in charge.items()},
        paid=p['training_caps_pass'],won=p['paired_win'],both_physical=p['both_physical_win'],
        submitted=len(trace),end=run['reason'],ratios=p['ratio'],score_without_last_focus=run['base_best'],
        primary={s:{k:p[s].get(k)for k in ['F','max_poly_um','fine_um','avg_poly_um','real_max_poly_um',
                         'mtf50','mtf100','common_gap','real_common_gap','valid','real_valid','signed_d100',
                         'max_lateral_um','max_distortion','efl','independent_F_error']} for s in ('original','joint')})

def publish(dest,groups):
    r=[analyze(g) for g in groups]
    require(r and len(set(v['key']for v in r))==len(r),'unique groups')
    save(dest/'effects.json',dict(source=digest(__file__),groups=r,
        interpretation='Post-selection. Each cost pair is [joint,original], including first generation. Time includes challenger build. No anytime guarantee.'))
    header=['group','seed','budget','method','version','winner','nominees','winner_stage','status','within','dual_win','both_physical',
        'frontier_tests','solved_topk','material_pairs','minimum_glass_changes_from_prefix','minimum_sign_changes_from_prefix',
        'minimum_joint_changes_from_prefix','minimum_joint_changes_from_author','F_after_first','F_without_final_sensor']
    header+=[k+'_'+s for k in r[0]['primary']['original'] for s in ['original','joint']]
    header+=[k+'_'+s for k in r[0]['charge'] for s in ('joint','original','joint_over_original')]
    with (dest/'effects.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(header)
        for a in r:
            c=a['settings'];h=a['joint_nearest_first']
            row=[a['key'],a['seed'],a['budget'],c['method'],c['version'],a['winner'],a['submitted'],a['winner_tag'],a['end'],
                 a['paid'],a['won'],a['both_physical'],a['screens'],a['model_topk_count'],a['screened'],
                 h['optical'],h['signs'],h['joint'],a['joint_nearest_author']['joint'],a['first_F'],a['score_without_last_focus'][1]]
            row+=[a['primary'][s][k]for k in a['primary']['original']for s in ['original','joint']]
            for key,z in a['charge'].items():row+=z+[a['resource_ratios'][key]]
            require(len(header)==len(row),'CSV width')
            w.writerow(row)
            print(a['key'],a['winner_tag'],a['submitted'],a['model_topk_count'],a['screens'],h,a['resource_ratios'])

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path)
    ap.add_argument('groups',type=Path,nargs='+')
    args=ap.parse_args()
    publish(args.dest,args.groups)

