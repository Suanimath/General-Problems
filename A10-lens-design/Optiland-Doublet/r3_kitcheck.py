"""Check the isolated positive-cubature kit without Optiland or a CUDA runtime."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import json,os,tempfile,sys,subprocess,math


def validate_rules(old,new):
    # Different NumPy builds can round the four-point Gauss weights differently.
    # Verify all computations against the same analytic weights and moments.
    a,b=map(json.loads,(old,new))
    assert len(a)==len(b)==4
    eps=0.
    for r,s in zip(a,b):
        assert r.keys()==s.keys()
        if r['degree']!=7:
            assert r==s
            continue
        rows=r.pop('axis')
        cols=s.pop('axis')
        assert r==s and len(rows)==len(cols)==4
        for i,(p,q) in enumerate(zip(rows,cols)):
            assert p[:2]==q[:2] and len(p)==len(q)==3
            target=(18.+(-1 if i in (0,3) else 1)*math.sqrt(30.))/72.
            eps=max(eps,abs(p[2]-q[2]))
            assert max(abs(p[2]-target),abs(q[2]-target),eps)<5.e-16
    return eps


def run():
    archive=Path('runs/r3pupil_source.zip');record=json.loads(Path('runs/r3rulekit.json').read_text())
    assert record['kit']==sha256(archive.read_bytes()).hexdigest()
    results=[]
    with tempfile.TemporaryDirectory(prefix='pupil-math-')as td:
        with ZipFile(archive)as z:
            assert z.testzip()is None
            assert set(z.namelist())==set(record['members'])|{'SHA256SUMS'}
            for k,h in record['members'].items():
                assert not Path(k).is_absolute() and '..' not in Path(k).parts
                assert sha256(z.read(k)).hexdigest()==h
            z.extractall(td)
        root=Path(td)
        env=dict(os.environ)
        env.pop('PYTHONPATH',None);env.pop('RELEASE',None)
        for name,dst in [('minimal','minimal'),('border','border'),('class7','class7'),
                          ('direct7','direct7'),('exist7','exists7'),('pupil_rules','pupilrules')]:
            f=root/'runs'/('r3'+dst+'.json')
            original=f.read_bytes()
            h=sha256(original).hexdigest()
            f.unlink()
            a=subprocess.run([sys.executable,'-B','r3_'+name+'.py'],cwd=root,env=env,capture_output=True,text=True)
            if a.returncode:
                print(a.stderr);raise RuntimeError(name)
            h1=sha256(f.read_bytes()).hexdigest()
            err=0.
            if name=='pupil_rules':
                err=validate_rules(original,f.read_bytes())
            else:assert h==h1,name
            results.append(dict(name=name,document=f.name,sha256=h1,original=h,bitwise=h==h1,weight_diff=err))
            print(name,h1[:12],h==h1,err)
    Path('runs/r3kitcheck.json').write_text(json.dumps(dict(kit=record['kit'],checks=results),indent=2)+'\n')


if __name__=='__main__':run()

