"""Collect counts, distinguish provisional results and verify locked designs."""
from far_exact import *
from far_hard import distortion
from audit import System,score
import csv,hashlib

def read(key):return json.loads(Path(key).read_text())

def campaigns():
    runs=[]
    for suffix,fit in (('X','X'),('Y','Y'),('Z','Z'),('grid','grid'),('focus','F'),('slice','S')):
        key='far_'+suffix;dst='far_'+fit+'fit'
        j=read('runs/'+key+'_scan.json')
        if 'runs' in j:
            rows=j['runs'];cols=('samples','admitted','trace')
        elif 'anchors' in j:
            rows=j['anchors'];cols=('count','accepted','valid')
        else:
            rows=j['stages'];cols=('tested','admitted','traced')
        tried,accepted,trace=(sum(x[col]for x in rows)for col in cols)
        src=np.load('models/'+key+'.npz')
        calibrated=np.load('models/'+dst+'.npz')
        held=np.load('models/'+dst+'_bounds.npz')
        assert len(src['z'])==len(held['i']) and np.all(src['i']==held['i'])
        top=np.argmin(calibrated['c'])
        x=calibrated['z'][top];i=calibrated['i'][top];s=calibrated['s'][top]
        u,c,_=measure(x,i,s,5,.000015)
        row=dict(bank=key,trial_count=tried,geometric_admission=accepted,rough_pass=trace,
                 refined=len(src['z']),retained=len(calibrated['z']),best_native_um=u,violation=c,
                 front=names[i[0]],rear=names[i[1]])
        runs.append(row)
        print(key,tried,accepted,trace,len(src['z']),len(calibrated['z']),round(u,9))
    counts={key:sum(row[key]for row in runs)for key in ('trial_count','geometric_admission','rough_pass','refined','retained')}
    with Path('runs/far_search.csv').open('w')as f:
        table=csv.DictWriter(f,fieldnames=runs[0].keys());table.writeheader();table.writerows(runs)
    print('totals',counts)
    return counts

def frozen(path):
    key=path.name.split('.')[0];doc=read(path)
    assert key.startswith('far_') and doc['official'] and doc['eligible'] and not doc['violations']
    optics=System(doc);assert optics.epd==12.5
    p=read('models/'+key+'.json')
    d=np.array(p['state'])
    dense=distortion(d,*[catalog[name][1]for name in p['ids']],np.arange(1,3001)*.001)
    fields=(0.,1.5,3.)
    coarse=[optics.field(t,16,64,True) for t in fields]
    fine=[optics.field(t,48,192,True) for t in fields]
    loss=score(fine);err=abs(loss-doc['score'])
    assert err<1.e-7 and abs(score(coarse)-doc['score'])<1.e-7
    assert max(abs(x['distortion_pct']*.01-dense[int(t*1000)-1])for x,t in zip(fine[1:],fields[1:]))<1.e-7
    scan=[optics.field(t,24,96,True) for t in np.linspace(0.,3.,25)]
    with Path('runs/'+key+'_fields.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=scan[0].keys());w.writeheader();w.writerows(scan)
    allchecks=scan+fine+coarse
    margin=min(x['radial_margin_mm'] for x in allchecks)
    travel=min(x['min_travel_mm'] for x in allchecks)
    aim=max(x['max_stop_miss_mm'] for x in allchecks)
    cosine2=min(x['min_cos2'] for x in allchecks)
    assert margin>=-1.e-7 and travel>=-1.e-8 and aim<1.e-8 and cosine2>0
    assert max(abs(dense))<=.005
    h=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    info=cert(path)
    row=dict(key=key,score_official=doc['score'],rms_um=20.*np.sqrt(doc['score']),
            cartesian_16=score(coarse),cartesian_48=loss,cartesian_abs_error=err,
            EFL_mm=optics.efl,EPD_mm=optics.epd,FC_mm=abs(optics.focus[0]-optics.focus[2]),
            max_abs_distortion_pct=100.*max(abs(dense)),peak_deg=(np.argmax(abs(dense))+1)*.001,
            front_mm=d[4],gap_mm=d[5],rear_mm=d[6],BFD_mm=d[7],track_mm=sum(d[4:8]),
            first_d_power=d[14],second_d_power=d[15],first=p['ids'][0],second=p['ids'][1],
            sha256=h,lowest_margin_mm=margin,min_travel_mm=travel,max_stop_miss_mm=aim,
            min_cos2=cosine2,max_rms25_um=max(t['rms_um'] for t in scan))
    print(key,doc['score'],err,'D%',row['max_abs_distortion_pct'],flush=True)
    return row,info
if __name__=='__main__':
    total=campaigns()
    rows,proof=zip(*(frozen(p)for p in sorted(Path('models').glob('far_*.report.json'))))
    with Path('runs/far_locked.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    out=dict(totals=total,n_official=len(rows),max_cartesian_error=max(r['cartesian_abs_error']for r in rows),
             max_distortion_pct=max(r['max_abs_distortion_pct']for r in rows),
             lowest_official=min(r['score_official']for r in rows),proof=proof)
    print('summary',out['n_official'],out['max_cartesian_error'],out['max_distortion_pct'])
    Path('runs/far_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
