"""Independent post-evaluation verification, invoking the existing verifier.

Only the independent verifier's report writer is redirected to x4 file names.
The challenge CLI and its outputs are never changed.
"""
import audit,beam_audit,blank,branch_cone
from pathlib import Path
import json,sys,hashlib
def wrapped(label,N,fields=(0,10,20,30),freq=(20.,),atten=True,args=None):
    d=audit.mtf(audit.get(label,atten) if args is None else args,N,fields,freq)
    d.update(fields=fields,freq=freq,N=N)
    Path('runs/'+label+'_'+str(N)+'.json').write_text(json.dumps(d,indent=2)+'\n')
    print(label,N,d['score'],flush=True)
    return d
def check(key,deep=True):
    assert key.startswith('x4')
    audit.report=wrapped
    audit.audit(key)
    beam_audit.run(key)
    if deep:blank.verify(key)
    confirmed=False
    for args in ((),(.30,.38),(.32,.41),(.28,.35),(.24,.30),(.33,.4,5.,6.)):
        try:
            branch_cone.certificate(key,*args)
            confirmed=True;break
        except AssertionError:continue
    print('holder cert',confirmed,flush=True)
    a=json.load(open('models/'+key+'.report.json'))
    b=json.load(open('runs/'+key+'_audit.json'))
    assert abs(a['score']-b['autocorrelation'])<1.e-10
    sha=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    assert b['sha256']==sha
    print('verified',key,a['score'],sha,flush=True)
if __name__=='__main__':
    check(sys.argv[1],len(sys.argv)==2)
