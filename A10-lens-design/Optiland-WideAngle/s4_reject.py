"""Run negative control through the pinned CLI. Never add to an upload bundle."""
from x4glue import actual,build
from pathlib import Path
import os,sys,json,tempfile,subprocess,hashlib

def negative(key='s4topB',audit='s4top14',dst='s4top14diagnostic'):
    P=Path('models')/(dst+'.json')
    assert 'diagnostic' in dst and not P.exists()
    info=json.loads(Path('runs/'+audit+'_face.json').read_bytes())
    cfg=json.loads(Path('models/'+key+'.json').read_bytes())
    assert cfg['contacts']==[3,7] and info['source']==key and len(info['clear_radii'])==14
    cfg.update(interface_clear_radii_mm=info['clear_radii'],diagnostic_only=True)
    P.write_text(json.dumps(cfg,indent=1))
    build(dst)
    lens=Path('models/'+dst+'.optiland.json').resolve()
    cli=Path(os.environ['RELEASE'])/'challenge_evaluator.py'
    with tempfile.TemporaryDirectory()as folder:
        out=Path(folder)/'report.json'
        run=subprocess.run([sys.executable,str(cli),str(lens),'--challenge','wide_angle','--output',str(out)],
            cwd=folder,stdout=subprocess.PIPE)
        assert out.exists(),run.stdout[-450:]
        x=json.loads(out.read_bytes())
        Path('runs/'+dst+'_negative.json').write_text(json.dumps(dict(sha256=hashlib.sha256(lens.read_bytes()).hexdigest(),
           cli=hashlib.sha256(cli.read_bytes()).hexdigest(),returncode=run.returncode,report=x),indent=1)+'\n')
        print(dst,x['status'],x.get('eligible'),x.get('score'),str(x.get('violations'))[:530],flush=True)
if __name__=='__main__':negative()

