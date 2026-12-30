"""Plain catalogue geometry -> 15 physical surfaces -> independent CLI & tests.

Usage e.g. python w5_finish.py w5realB 0 s4w5A full,tight export
The 'export' mode also judges and independently traces the selected point.
No network or upload. Never touches an existing prescription.
"""
import sys,os,time,subprocess,hashlib,json,re
import numpy as np
from pathlib import Path
from model import names,save
from x4contact import joint
from optical import mtf

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(*args):
    ts=time.monotonic()
    print('run',*args,flush=True)
    subprocess.run([sys.executable,'-u',*args],check=True)
    print('duration',args[0],time.monotonic()-ts,flush=True)
def finish(batch,index,name,levels="full,tight",mode="polish",cap=".999954",floor=".05",guard="1."):
    assert re.fullmatch("s4w5[A-Za-z0-9]+",name) and mode in ('polish','export','audit')
    assert re.fullmatch("w5[A-Za-z0-9]+",batch) and index.isnumeric()
    base=Path("runs")/(batch+"_parts")/(batch+'p'+index)
    p=base.with_suffix('.npz');r=base.with_suffix('.json')
    cfg=json.loads(r.read_bytes())
    assert cfg['real'] and cfg['fraction']>=1.-1.e-8 and 'score256'in cfg
    v=np.load(p)
    I=v['I'];b=v['b'];assert np.isfinite(b).all() and [names[i]for i in I]==cfg['glass']
    def des(label,ext='.json'):return Path('models')/(label+ext)
    def verify(name0,old):
        check=json.loads(des(name0).read_bytes())
        assert check['ids']==cfg['glass'] and check.get('joint') and check['slot']==13
        assert abs(check['gap']-.0003*float(guard))<1.e-11
        if old:
            status=json.loads(Path('runs/'+name0+'_wave.json').read_bytes())
            assert status['source']==old and float(cap)==status['cap_limit'] and float(floor)==status['exposure']
            return status['estimate']
        assert np.array_equal(np.r_[check['z'],check['efl'],check['fno']],b)
        return cfg['score256']
    src=name+'start'
    if not des(src).exists():
        val=mtf(joint(b,I),256)['score'][0]
        assert abs(val-cfg['score256'])<1.e-10 and abs(b[5]-b[6])<1.e-12 and b[21]==b[31]==0.
        save(src,b[:33],I,13,*b[33:35],joint=True,contact_after_element=3,contacts=[3],gap=.0003*float(guard),
             margin=cfg['fit']['slack'],predicted=val,cap_limit=float(cap),source=str(p),source_sha256=sha(p))
    data=dict(source=str(p),sha256=sha(p),start=verify(src,None),batch=batch,grid=256,polish=[])
    for j,level in enumerate(levels.split(',')):
        dst=name+'step'+str(j)
        assert level in ('short','small','full','tight')
        if not des(dst).exists():
            call("s4_zoom.py",','.join([src,dst,cap,floor,level,guard]))
        result=verify(dst,src)
        data['polish'].append(dict(id=dst,level=level,score=result))
        src=dst
    note=Path('runs')/(name+'_finish.json')
    print('progress',name,data,flush=True)
    if not note.exists():note.write_text(json.dumps(data,indent=1)+'\n')
    else:assert json.loads(note.read_bytes())==data
    if mode=='polish':return
    if not des(name).exists():call('s4_glue.py',src,name)
    assert json.loads(Path('runs/'+name+'_face.json').read_bytes())['source']==src
    if not des(name,'.optiland.json').exists():
        import x4glue
        x4glue.build(name)
    judge='../Optiland-Results/s4_judge.py'
    call(judge,'wide_angle',name,'w5')
    report=json.loads(des(name,'.report.json').read_bytes())
    assert report['eligible'] and report['official'] and abs(report['score']-result)<1.e-10
    call('x4faceaudit.py',name)
    call('x4glue.py','flux',name)
    print('verified',name,report['score'],sha(des(name,'.optiland.json')),flush=True)
if __name__=='__main__':finish(*sys.argv[1:])
