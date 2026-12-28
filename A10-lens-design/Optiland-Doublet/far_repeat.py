"""Recover the fixed-EFL reference score without using a reference lens as seed."""
from far_chart import *
from finish import refine

def polish(source,dest):
    assert source.startswith('far_') and dest.startswith('far_')
    z,i,s=load(source)
    fixed=100.99999998
    log=[]
    for k in [3,4,5]:
        z=refine(z,i,s,k,2.e-9,nit=25,fixed_f=fixed)
        u,c,a=measure(z,i,s,5,0.)
        assert c<=0. and a[9]==fixed and a[8]==6.25
        log.append(dict(k=k,rms_um=u,score=(u/20.)**2,state=a.tolist()))
    print(dest,log[-1]['rms_um'],log[-1]['score'],flush=True)
    save(dest,z,i,s,k=5,eps=0.)
    return dict(from_state=source,to_state=dest,iterations=log)

if __name__=='__main__':
    results=[polish('far_recovered','far_equal'),polish('far_Stune','far_equal_slice')]
    Path('runs/far_repeat.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
