"""Fit a prescribed mixture of competition fields and a uniform angular measure.

The second part uses trapezoidal integration in field angle on a 2.5 degree
grid. In particular this grid contains 27.5 degrees. The independent CUDA
validation uses 0.125 degree spacing and exact 256-sample discrete OTFs.
The four competition fields retain their usual equal weights in all reports.
"""
from branch_vertex import *

primary=(0.,10.,20.,30.)

class Uniform(Annular):
 def __init__(self,I,slot,beta,step):
  assert slot in (3,4) and 0.<=beta<=1.
  fields=tuple(np.arange(0.,30.+step/10.,step))
  assert set(primary)<=set(fields) and fields[-1]==30.
  self.beta=beta
  weights=np.ones(len(fields));weights[[0,-1]]=.5
  self.weight=4.*beta*weights/weights.sum()+(1.-beta)*np.isin(fields,primary)
  assert abs(self.weight.sum()-4.)<2.e-13
  super().__init__(I,slot,fields=fields,gap=.05001,margin=.003)
  self.stop_clearance=.02001;self.full_stop=False;self.dlimit=.019991
  self.cap_limit=.995;self.hold_nominal=True
  self.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(fields)))
 def evaluate(self,x,n,m):
  r,g,M=super().evaluate(x,n,m)
  count=len(self.fields)
  q=np.sqrt(self.weight)
  factors=np.r_[np.repeat(q,2),np.repeat(q,(len(r.v)-2*count)//count)]
  r=r*factors
  target=np.sum(self.weight[:,None]*(1.-M.v)**2)/8.
  assert abs(polish.loss(r)-target)<3.e-12
  return r,g,M

def fit(src,key,beta,step=2.5):
 assert key.startswith('branch_') and src.startswith('branch_')
 cfg=json.loads(Path('models/'+src+'.json').read_text())
 z,I=load(src);slot=cfg['slot']
 E,F=23.52015,3.80005
 assert (cfg['efl'],cfg['fno'])==(E,F)
 task=Uniform(I,slot,beta,step)
 x=np.r_[z,E,F]
 stages=[(5,6,34),(7,8,36),(8,10,28)]
 for n,m,k in stages:x=polish.run(task,x,n,m,k,E-1.e-8,F-1.e-8,0)
 r,g,M=task.evaluate(x,n,m)
 save(key,x[:33],I,slot,E,F,predicted=polish.loss(r),gap=task.gap,margin=float(g.v.min()))
 d=mtf(prescription(x[:33],I,slot,E,F),256);d.update(fields=primary,freq=(20.,),N=256)
 Path('runs/'+key+'_256.json').write_text(json.dumps(d,indent=2)+'\n')
 checks={k:float(v) for k,v in precheck(get(key,False),angles=np.arange(481)*.0625,nr=180).items()}
 try:witness=bc.certificate(key)
 except AssertionError:witness=None
 q=dict(key=key,src=src,slot=slot,fields=task.fields,weights=task.weight.tolist(),beta=beta,
        range=stages,reserve=[task.gap,task.margin,task.stop_clearance,task.dlimit,E,F],
        cap_limit=task.cap_limit,flat_support=False,slack=float(g.v.min()),apex=.0006,
        checks=checks,active=[labels(task)[j]for j in np.flatnonzero(g.v<5.e-7)],
        estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),
        T_mean=float(np.mean(d['absorption_only_transmission'])),score_predicted=polish.loss(r),
        tangential_min=float(M.v[:,0].min()),curve=M.v.tolist())
 q['candidate']=bool(q['slack']>-1.e-6 and checks['air']>.05 and checks['max_d']<.02 and checks['minL']>0
     and checks['ttl']<80 and checks['edge']>1 and checks['center']>2 and witness
     and min(witness['previous_lower_bound'],witness['next_lower_bound'])>.02)
 Path('runs/'+key+'_envelope.json').write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
 print('uniform',key,q['candidate'],q['estimate'],q['T_min'],q['tangential_min'],checks['max_d'],flush=True)

if __name__=='__main__':
 os.environ['BRANCH_APEX']='.0006';os.environ['WIDE_DISCRETE']='0'
 for spec in sys.argv[1:]:
  a,b,c,*d=spec.split(',')
  try:fit(a,b,float(c),*map(float,d))
  except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:print('failed',b,e,flush=True)
