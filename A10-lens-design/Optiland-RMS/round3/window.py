"""Physical sensitivity around a prescription. No refocus or aperture resizing."""
from physical_check import *
from scipy.optimize import brentq
def analyze(key,target=4.9069e-5,suffix=""):
 lens=Prescription(key)
 p=lens.f
 limit=target*625.
 # Coordinates in the final homogeneous half space vary affinely with the
 # position of the sensor. Their centered mean square is exactly quadratic.
 def msq(s):
  if lens.check(s)<-1.e-9:raise ValueError('surface intersection')
  v=np.array([lens.image(s,t,10,32) for t in lens.angles])
  assert v[:,6].min()>-1.e-8
  return np.mean(v[:,0]**2)
 def focus(d):
  q=p.copy();q[-1,1]+=d*.001
  return msq(q)
 c=focus(0)
 u,v=focus(-1.),focus(1.)
 a=(u+v)*.5-c;b=(v-u)*.5
 for d in (-.32,.75):
  assert abs(focus(d)-(a*d*d+b*d+c))<1e-10
 assert c<limit and a>0
 roots=np.sort(np.roots([a,b,c-limit]))
 bound=np.array([(10.-p[-1,1])*1000,(80.-p[:,1].sum())*1000])
 safe=[max(roots[0],bound[0]),min(roots[1],bound[1])]
 out=dict(target_M=target,baseline_rms_um=float(np.sqrt(c)),sensor_quadratic=[a,b,c],optical_interval_um=roots.tolist(),axial_constraints_um=bound.tolist(),intersection_um=safe)
 # Vary only the axial spacing between the 4th & 5th lenses, if present.
 # Keep the absolute sensor position and all other internal separations fixed.
 print(key,'sensor window um',roots,'bounds',bound,'intersection',safe)
 if len(p)==12 and 7 in lens.air:
  def f(delta):
   s=p.copy();s[7,1]+=delta*.001;s[-1,1]-=delta*.001
   return msq(s)-limit
  cuts=[]
  for sign in [-1.,1.]:
   hi=sign*min(.99*lens.check(p)*1000 if sign<0 else (p[-1,1]-10.)*1000,1.)
   if f(hi)>0:cuts.append(brentq(f,min(hi,0),max(hi,0),xtol=2.e-9))
   else:cuts.append(None)
  print('gap-only local crossing of benchmark level um',cuts)
  out['gap_threshold_um']=cuts
 json.dump(out,open('runs/window_'+key+suffix+'.json','w'),indent=2)
if __name__=='__main__':
 for key in sys.argv[1:]:
  analyze(key)
  ref=json.load(open('models/bassarab.report.json'))['score']
  if json.load(open('models/'+key+'.report.json'))['score'] < ref:
   analyze(key,ref,'_vs_bassarab')
