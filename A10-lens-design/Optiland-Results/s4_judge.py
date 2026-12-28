"""Repeat the unmodified competition CLI and bind its report to the JSON."""
from pathlib import Path
import json,os,tempfile,subprocess,sys
from verify import compare, sha

root=Path(__file__).resolve().parent
work={'rms':root.parent/'Optiland-RMS/round3/models','wide_angle':root.parent/'Optiland-WideAngle/models'}
old={'rms':'fixed2','wide_angle':'trim3'}

def check(challenge,label='baseline',prefix='s4'):
    release=Path(os.environ['RELEASE']).resolve()/'challenge_evaluator.py'
    folder=work[challenge]
    key=old[challenge] if label=='baseline'else label
    candidate=folder/(key+'.optiland.json')
    previous=folder/(key+'.report.json')
    if label=='baseline':
        candidate=root/'Optiland-submit-08'/(challenge+'.optiland.json')
        assert candidate.read_bytes()==(folder/(key+'.optiland.json')).read_bytes()
    out=root/'runs'/(prefix+'_'+key+'_judge.json')
    with tempfile.TemporaryDirectory()as f:
        tmp=Path(f)/'report.json'
        run=subprocess.run([sys.executable,str(release),str(candidate),'--challenge',challenge,'--output',str(tmp)],
            cwd=f,stdout=subprocess.PIPE)
        if not tmp.exists():
            print(run.stdout.decode()[-300:]);raise RuntimeError('no CLI report')
        raw=tmp.read_bytes()
    data=json.loads(raw)
    if out.exists():assert json.loads(out.read_bytes())==data
    else:out.write_bytes(raw)
    print(key,challenge,data['status'],data.get('score'),data.get('violations'))
    score,n,h=compare(challenge,candidate.read_bytes(),raw)
    assert not run.returncode
    if previous.exists():assert data==json.loads(previous.read_bytes())
    else:previous.write_bytes(raw)
    print(h,'checked',n,'CLI',sha(release.read_bytes()))
if __name__=='__main__':check(*sys.argv[1:])
