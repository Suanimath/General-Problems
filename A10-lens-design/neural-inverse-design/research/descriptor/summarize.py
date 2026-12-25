"""Read archived outcomes only. No simulator, fitting, or external packages."""
from pathlib import Path
import json,csv,statistics as stats
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
def read(p):return json.loads(p.read_text())
def get(src,name):
    t=D/src
    p=read(t/(name+'.json')) if src not in ('DG00','DG03') else {}
    x=read((t if src=='DG00' else t/'author')/(name+'.json'))
    g=read(t/f'quality_12_40_21/{name}.json')
    assert x['q']==g['q'] and x['ids']==g['ids'] and x['f']==g['f']
    assert abs(x['F']-sum(x['terms'].values()))<1.e-11
    if src!='DG00':
        assert x['feasible_box'] and x['terms']['dropped_x10']==0. and abs(x['delta'])<1.e-12
    return x,g,p
def digest():
    meta=read(D/'DG00/input.json')
    rows=[];selected={}
    for src in ['DG00','DG02','DG03','DG04','DG05','DG06']:
        raw=read(D/src/'candidates.json')
        for name,v in sorted(raw.items(),key=lambda x:int(x[0].split('_')[1])):
            # DG03 cases contain several distance-based roundings per initial state.
            x,g,p=get(src,name)
            assert x['q']==v['q'] and x['ids']==v['ids']
            if src=='DG03':p=read(D/src/('_'.join(name.split('_')[:2])+'.json'))
            gap=g['common_gap']
            rec=dict(source=src,trial=name,sensor='free' if v['free'] else 'paraxial',
                 strict_training=p.get('cylinder'),start_id=p.get('source',p.get('j')),
                 method=p.get('method',p.get('mode')),anchor=p.get('anchor'),beta=p.get('beta'),
                 F_author=x['F'],delta=x.get('delta'),box=x['feasible_box'],loss_dropped=x['terms']['dropped_x10'],
                 f_mm=x['efl'],EPD_mm=x['epd'],max_poly_um=g['max_poly_um'],avg_poly_um=g['avg_poly_um'],
                 max_d_um=g['max_d_um'],max_lateral_um=g['max_lateral_um'],max_distortion_pct=g['max_distortion'],
                 min_step_mm=g['min_forward'],cap_gap_mm=g['min_gap'],cylinder_gap_mm=gap,
                 cylinder_check=gap is not None and gap>.255 and g['min_forward']>.255 and g['min_gap']>.255,
                 length_mm=g['length_mm'],glass_names=' '.join(meta['names'][j] for j in x['ids']),
                 cpu_feedback_only_s=p.get('cpu'),accepted=None,forward_solver_rays=None,derivative_solver_rays=None)
            if src=='DG06':
                rec['accepted']=sum(t.get('accepted',False) for t in p['steps'])
                runs=[p['initial']['cost']]+[t['fit']['cost'] for t in p['steps'] if 'fit'in t]
                rec['forward_solver_rays']=sum(t['forward_rays'] for t in runs)
                rec['derivative_solver_rays']=sum(t['derivative_rays'] for t in runs)+sum(t['jac_rays'] for t in p['steps'])
                if name in ('trial_31','trial_35','trial_34','trial_32','trial_12'):
                    selected[name]=dict(summary=rec,author=x,quality=g,source_record=src+'/'+name+'.json')
            rows.append(rec)
    with (ROOT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    out=dict(source=meta['commit'],unit='mm',wavelength_nm=meta['wavelengths'],q_order=[
               '10 finite radii at surfaces 0 1 2 3 4 6 7 8 9 10',
               '8 vertex gaps after surfaces 0 1 2 3 6 7 8 9',
               'only for free mode, last vertex to common image plane'],
             fixed_gaps_after_4_5=[14.2530593,12.4281291],glass_after=[0,2,3,6,7,9],selected=selected)
    (ROOT/'selected.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(len(rows),'rows including the two template modes')
    dg=[r for r in rows if r['source']=='DG06']
    for j in range(4):
        r=dg[j::4];print(j,*(round(stats.median(v[k] for v in r)*fac,5) for k,fac in
           [('F_author',1.e6),('max_poly_um',1.),('cpu_feedback_only_s',1.),('forward_solver_rays',1.),('derivative_solver_rays',1.)]))
    for k in ['F_author','max_poly_um']:
        print(k,'joint lower',sum(a[k]<b[k] for a,b in zip(dg[0::4],dg[2::4])),'out of',len(dg)//4)
    print('with cylinder',sum(v['cylinder_check'] for v in dg))
if __name__=='__main__':digest()
