"""Retain all contest constraints while measuring the effect of engineering reserves."""
from pathlib import Path
from polish import prepare,run,loss,save,report
from precheck import precheck,get
import numpy as np
import os,sys,json
from shadow import labels

# gap, centre/edge safety, stop support, peak distortion, EFL, f/#.
options={
  'matched':(.05,.003,.02,.019935,23.52015,3.80005),
  'field':(.05,.003,.02,.019991,23.52015,3.80005),
  'narrow':(.01,.0005,.005,.019991,23.52015,3.80005),
  'thin':(.002,.0002,.0015,.019995,23.52002,3.800004),
  'fine':(.0003,.00006,.0006,.019998,23.52001,3.800002),
  'normal':(.05,.003,.02,.019991,23.522,3.8005),
}


def fit(src,key,preset='narrow',disc=False,steps=None):
    gap,margin,stop,dist,efl,fno=options[preset]
    os.environ['WIDE_DISCRETE']='256' if disc else '0'
    task,x=prepare(src,gap,margin)
    task.dlimit=dist
    task.full_stop=not bool(int(os.getenv('SLOPED_SUPPORT','0')))
    task.cap_limit=float(os.getenv('CAP_LIMIT','.995'))
    task.stop_clearance=stop
    assert len(task.extras)>=230
    task.hold_nominal=True
    x[33:]=efl,fno
    if steps is None:
        steps=[(5,6,28),(7,8,31),(8,10,26)] if not disc else [(6,7,18),(8,10,18)]
    for n,m,it in steps:
        x=run(task,x,n,m,it,efl-1.e-8,fno-1.e-8,0)
    r,g,M=task.evaluate(x,n,m)
    active=[labels(task)[k] for k in np.flatnonzero(g.v<5.e-7)]
    save(key,x[:33],task.I,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=gap)
    pre={k:float(v)for k,v in precheck(get(key,False),angles=np.arange(481)*.0625,nr=180).items()}
    data=report(key,256)
    result=dict(key=key,src=src,preset=preset,reserve=list(options[preset]),range=steps,
      discrete=bool(disc),flat_support=task.full_stop,cap_limit=task.cap_limit,active=active,slack=float(g.v.min()),checks=pre,
      score_predicted=loss(r),estimate=data['score'][0],T_min=float(np.min(data['absorption_only_transmission'])),
      T_mean=float(np.mean(data['absorption_only_transmission'])))
    assert g.v.min()>-1.e-6 and pre['max_d']<.02 and pre['minL']>0 and pre['ttl']<=80
    assert pre['air']>0 and pre['edge']>1 and pre['center']>2
    Path('runs/'+key+'_envelope.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('fit',key,result['estimate'],result['T_min'],pre['max_d'],flush=True)
    return result


if __name__=='__main__':
    for pair in sys.argv[2:]:
        src,key=pair.split(':')
        fit(src,key,sys.argv[1],bool(int(os.getenv('REFIT_DISCRETE','0'))))
