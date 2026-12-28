"""Matched 3+5 / 4+4 end stage, with a common 50.01 um glass reserve.

Use the ordinary final solver for the controlled comparison. An optional
separate second-order-correction solve is recorded as a distinct run.
"""
from branch_vertex import *
from branch_soc import corrected
from shadow import labels

def matched(src,key,soc=False):
 assert key.startswith('branch_')
 z,I=load(src)
 slot=json.loads(Path('models/'+src+'.json').read_text())['slot']
 E,F=23.52015,3.80005
 task=Annular(I,slot,gap=.05001,margin=.003)
 task.stop_clearance=.02001;task.full_stop=False;task.dlimit=.019991
 task.hold_nominal=True;task.cap_limit=.995
 task.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(task.fields)))
 x=np.r_[z,E,F];steps=[(5,6,34),(7,8,36),(8,10,28)]
 runner=corrected if soc else polish.run
 for n,m,it in steps:x=runner(task,x,n,m,it,E-1.e-8,F-1.e-8,0)
 r,g,M=task.evaluate(x,n,m);arg=prescription(x[:33],I,slot,E,F)
 save(key,x[:33],I,slot,E,F,predicted=polish.loss(r),margin=float(g.v.min()),gap=task.gap)
 d=mtf(arg,256);d.update(fields=task.fields,freq=(20.,),N=256)
 Path('runs/'+key+'_256.json').write_text(json.dumps(d,indent=2)+'\n')
 try:witness=bc.certificate(key)
 except AssertionError:
  print('holder requires alternate slopes',key,flush=True);witness=None
 q={k:float(v)for k,v in precheck(get(key,False),angles=np.arange(481)*.0625,nr=180).items()}
 result=dict(key=key,src=src,slot=slot,second_correction=soc,
      reserve=[task.gap,task.margin,task.stop_clearance,task.dlimit,E,F],apex=.0006,
      steps=steps,slack=g.v.min(),active=[labels(task)[j]for j in np.flatnonzero(g.v<5.e-7)],
      checks=q,estimate=d['score'][0],predicted=polish.loss(r),T_min=float(np.min(d['absorption_only_transmission'])))
 result['candidate']=bool(result['slack']>-1.e-6 and q['air']>.05 and q['max_d']<.02 and q['minL']>0 and q['ttl']<80.
    and q['edge']>1. and q['center']>2. and witness and min(witness['previous_lower_bound'],witness['next_lower_bound'])>.02)
 print('matched',key,result['estimate'],result['T_min'],result['candidate'],result['slack'],q['max_d'],flush=True)
 Path('runs/'+key+'_envelope.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 os.environ['BRANCH_APEX']='.0006'
 for spec in sys.argv[1:]:
  a,b,c=spec.split(',')
  try:matched(a,b,bool(int(c)))
  except (ArithmeticError,ValueError)as e:print('failed',b,e,flush=True)
