"""Post-selection total-track sensitivity from sealed CUDA archive audits.

Do not export new champions. Only compare the stored source F, nominal 41-field
and physical 21-field values for designs passing both sampled geometry checks.
"""
from base_dg import DATA,FIXED,CODE_F,read,save,require
from gpu_runtime import digest
from pathlib import Path
from argparse import ArgumentParser
from math import fsum
import csv

def read_candidates(pair,archive):
    p=read(pair/'paired.json')
    s=read(archive/'census.json')
    require(digest(pair/'paired.json')==s['source'] and s['type']=='posthoc_archive','same pair')
    g=p['groups']
    root=DATA/g['author'];branch=DATA/g['branch']
    require(digest(root/'records.json')==p['artifacts']['author_input'] and
           digest(branch/'candidates.json')==p['artifacts']['joint_prescriptions'],'archive source')
    members=read(root/'records.json')['records']
    scored=read(branch/'candidates.json')
    require(len(members)+len(scored)==len(s['records']),'unique submissions')
    byname={}
    for k,ex in s['records'].items():
        before,key=k.split('_',1)
        if before=='joint':
            v=read(branch/'author'/(key+'.json'))
            require(all(scored[key][key1]==v[key1]for key1 in ('q','ids','free')),'alternative source')
        else:
            task=members[int(key)-1]
            require(task['index']==int(key) and before==('shared' if task['index']<=25 else 'original'),'task')
            v=task['after']
        require(ex['F']==v['F'] and v['free'] and abs(ex['F']-ex['replay'])<1.e-10*max(1.,ex['F']),'GPU replay')
        row=dict(name=k,track_mm=fsum([*v['q'][10:],*FIXED]),F=v['F'],nominal_valid=ex['nominal_valid'],
                 both_valid=ex['both_valid'],nominal_um=ex['grid41'].get('max_poly_um'),
                 physical_um=ex['real21'].get('max_poly_um'))
        byname[k]=row
    rb={}
    for family in ('original','joint'):
        all_rows=[byname[k]for k in s['groups'][family]]
        c=min(all_rows,key=lambda t:t['F'])
        require(c['F']==p[family]['F'] and abs(c['track_mm']-p[family]['sensor'])<=1.e-9,'winner identity')
        rb[family]=all_rows
    return p,s,rb

def frontier(rows):
    m=None;result=[]
    for r in sorted(rows,key=lambda v:(v['track_mm'],v['F'],v['name'])):
        if not r['both_valid']:continue
        if m is not None and m<=r['F']:continue
        m=r['F'];result.append(r)
    return result

def run(pair,archive,dest):
    p,s,src=read_candidates(pair,archive)
    tests={'one_efl':CODE_F,'1.25_efl':1.25*CODE_F,'1.5_efl':1.5*CODE_F,'1.75_efl':1.75*CODE_F,
           '2_efl':2.*CODE_F,'author_winner':p['original']['sensor'],'joint_winner':p['joint']['sensor']}
    who=[v for v in src['original']if v['both_valid']]
    if who:tests['author_valid_winner']=min(who,key=lambda v:v['F'])['track_mm']
    result={}
    by_side={k:frontier(rows)for k,rows in src.items()}
    for name,cap in tests.items():
        d=result[name]=dict(cap=cap)
        for tag,rows in src.items():
            bag=[r for r in rows if r['both_valid'] and r['track_mm']<=cap+1.e-9]
            shortlist=[v for v in by_side[tag] if v['track_mm']<=cap+1.e-9]
            v=min(bag,key=lambda r:(r['F'],r['track_mm'],r['name']),default=None)
            require(v==(shortlist[-1] if shortlist else None),'Pareto verification')
            d[tag]=dict(n=len(bag),best=v,new=sum(not x['name'].startswith('shared')for x in bag))
        a,b=[d[k]['best']for k in src]
        d['ratios']=({k:b[k]/a[k]for k in ('F','track_mm','nominal_um','physical_um') if a[k]}
                     if a is not None and b is not None else None)
    report=dict(seed=p['seed'],budget=p['budget'],pair=digest(pair/'paired.json'),census=digest(archive/'census.json'),
              script=digest(__file__),tests=result,frontiers=by_side,tolerance_mm=1.e-9,
              purpose='retrospective only, no use in optimizer or nomination')
    save(dest/'track.json',report)
    with (dest/'track.csv').open('w',newline='')as f:
        keys=list(src['original'][0])
        w=csv.DictWriter(f,fieldnames=['group']+keys)
        w.writeheader()
        for tag,values in src.items():
            for y in values:w.writerow(dict(group=tag,**y))
    for k in ('author_winner','author_valid_winner','1.5_efl'):
        if k in result:
            print(k,result[k]['cap'],[(result[k][j]['n'],(result[k][j]['best']or{}).get('name')) for j in src],result[k]['ratios'])
    return report

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('pair','archive','dest'):p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.pair,a.archive,a.dest)

