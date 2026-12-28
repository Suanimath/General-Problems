"""Use the small engineering-reserve profile of trim3 in a 3+5 layout.

All 16 lens-face clear radii are fixed before judging, using an
independent dense scan of the full rim. No stop or pupil is truncated.
"""
from branch_refine import *
from branch_cone import certificate
from branch_soc import corrected
from shadow import labels
from blank import peak,profiles
def assign(job,x):
 args=prescription(x[:33],job.I,job.slot,x[33],x[34],False)
 h,scan=peak(*args,angles=np.arange(241)*.125,az=720)
 scale,mm=job.blank_buffer
 aperture=h*(1.+.9*(scale-1.))+.85*mm
 q=precheck(args,np.arange(481)*.0625,360,fixed_faces=aperture)
 c=np.delete(args[0],args[1],axis=0)[:,0]
 R=np.repeat(np.max(aperture.reshape(8,2),1),2)
 light=dict(grid=scan,heights=h.tolist(),apertures=aperture.tolist(),min_radial_clearance_mm=float(min(aperture-h)),
   max_cap=float(np.max(abs(c)*R)))
 return aperture,{k:float(v)for k,v in q.items()},light
def tight(src,dst,mode):
 assert dst.startswith('branch_')
 z,I=load(src);slot=json.loads(Path('models/'+src+'.json').read_text())['slot']
 E,F=23.52001,3.800002;x=np.r_[z,E,F]
 job=Task(I,slot,gap=.0003,margin=.00006)
 job.hold_nominal=True;job.stop_clearance=.0006;job.full_stop=False;job.dlimit=.019998
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 m,b,job.cap_limit=profiles['small'];job.blank_buffer=(m,b)
 stages=[(5,6,33),(7,8,34),(8,10,34)]
 if mode=='warm':
  optimize.otf=geo
  try:x=corrected(job,x,4,4,100,E-1.e-8,F-1.e-8,0)
  finally:optimize.otf=otf
  stages=[(4,5,72),(6,7,60),(8,10,40)]
 runner=polish.run if mode=='plain' else corrected
 for n,m,it in stages:x=runner(job,x,n,m,it,E-1.e-8,F-1.e-8,0)
 r,g,M=job.evaluate(x,n,m)
 radii,q,light=assign(job,x)
 save(dst,x[:33],I,slot,E,F,predicted=polish.loss(r),gap=job.gap,margin=float(g.v.min()),fixed_face_radii_mm=radii.tolist())
 arg=prescription(x[:33],I,slot,E,F)
 d=mtf(arg,256);d.update(fields=job.fields,N=256,freq=(20.,))
 Path('runs/'+dst+'_256.json').write_text(json.dumps(d,indent=2)+'\n')
 try:holder=certificate(dst)
 except AssertionError:holder=None
 passed=bool(g.v.min()>-1.e-6 and light['max_cap']<1. and q['edge']>1. and q['center']>2. and q['air']>0 and q['max_d']<.02 and q['ttl']<80 and q['bfd']>12. and holder)
 result=dict(key=dst,src=src,mode=mode,profile='small',slot=slot,range=stages,checks=q,illumination=light,
     estimate=d['score'][0],score_predicted=polish.loss(r),slack=float(g.v.min()),T_min=float(np.min(d['absorption_only_transmission'])),
     T_mean=float(np.mean(d['absorption_only_transmission'])),blank_buffer=job.blank_buffer,cap_limit=job.cap_limit,
     reserve=[job.gap,job.margin,job.stop_clearance,job.dlimit,E,F],active=[labels(job)[j]for j in np.flatnonzero(g.v<5.e-7)],candidate=passed)
 Path('runs/'+dst+'_envelope.json').write_text(json.dumps(result,indent=2)+'\n')
 print('trim',dst,passed,result['estimate'],result['T_min'],result['slack'],q['max_d'],flush=True)
if __name__=='__main__':
 os.environ['WIDE_DISCRETE']='0'
 for spec in sys.argv[1:]:
  a,b,c=spec.split(',')
  try:tight(a,b,c)
  except (ValueError,ArithmeticError)as e:print('failed',b,e,flush=True)
