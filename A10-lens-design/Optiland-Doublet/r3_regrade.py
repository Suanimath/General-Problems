"""Run the release command line on exported files untouched by the optimizer."""
import os,sys,json,math,runpy,subprocess,tempfile
from hashlib import sha256
from pathlib import Path

def read(name):return json.loads(Path(name).read_bytes())

def check(label,g):
    lens=Path('models/'+label+'.optiland.json')
    archived=Path('models/'+label+'.report.json').read_bytes()
    compare=runpy.run_path('../Optiland-Results/verify.py')['compare']
    with tempfile.TemporaryDirectory()as tmp:
        target=Path(tmp)/'audit.json'
        args=[sys.executable,str(g),str(lens.resolve()),'--challenge','doublet','--output',str(target)]
        subprocess.run(args,cwd=tmp,stdout=subprocess.PIPE,check=True)
        data=target.read_bytes()
    score,n,file=compare('doublet',lens.read_bytes(),data)
    d=json.loads(data)
    assert json.loads(archived)==d and d['score']==score
    assert d['official'] and d['eligible'] and not d['violations'] and d['status']=='eligible'
    assert d['evaluator_version']=='2.1.0'
    ind=read('runs/independent_'+label+'.json')
    assert ind['locked_score']==score and abs(ind['independent_score']-score)<1.e-12
    r=[f['rms_mm']*1000 for f in d['field_metrics']]
    rms=math.sqrt(sum(v*v for v in r)/len(r))
    assert abs((rms/20)**2-score)<1.e-14
    print(label,score,ind['delta'],n)
    return dict(key=label,score=score,sha256=file,rms_um=rms,fields_um=r,validation_rays=n,
      report=sha256(archived).hexdigest(),independent=ind['independent_score'],same_parsed_report=True)

def main(target='r3regrade',*keys):
    g=Path(os.environ['RELEASE']).resolve()/'challenge_evaluator.py'
    if not keys:
        keys=['r2edge','r3focus','r3limit','r3rearfit9','r3widefit12','r3widefit93','r3eightBest']
        doc=read('runs/r3fit90_comparison.json')
        for k in ('pilot','full','reference'):
            for t in ('fixed','free'):
                keys.append(doc['groups'][k][t]['model'])
    rows=[check(k,g)for k in dict.fromkeys(keys)]
    out=dict(cli=sha256(g.read_bytes()).hexdigest(),evaluations=len(rows),records=rows,
        max_delta=max(abs(u['independent']-u['score'])for u in rows))
    Path('runs/'+target+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(*sys.argv[1:])
