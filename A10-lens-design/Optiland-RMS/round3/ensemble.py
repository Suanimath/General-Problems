"""Independent physical tolerancing at fixed absolute sensor position.
Draws are synthetic, conditional on specified error sizes. No inference of real yield.
"""
import sys,csv,json
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from physical_check import Prescription,build,grid
def perturb(lens,errors):
 S=lens.f.copy();nf=len(S)
 assert nf in (11,12)
 # The air-spaced version has a second curvature and spacing at the pair.
 # Share the same draws for all other variables across all layouts.
 r=np.arange(12);d=np.arange(11)+12
 if nf==11:r=np.delete(r,8);d=np.delete(d,7)
 S[:,0]/=1.+1.e-5*errors[r]
 shift=1.e-3*errors[d];S[:-1,1]+=shift;S[-1,1]-=shift.sum()
 assert abs(S[:,1].sum()-lens.f[:,1].sum())<5.e-12
 return S
def image(lens,S,n=5,m=14):
 xy,w=grid(n,m)
 a=np.arange(48)*np.pi/24
 pupil=np.ascontiguousarray(np.vstack((xy,np.column_stack((np.cos(a),np.sin(a))),[0.,0.])))
 M=len(pupil);out=np.empty((3,M,4));fields=[];margin=1.e5
 for theta in lens.angles:
  err=build().shoot(len(S),lens.l,M,np.deg2rad(theta),lens.a,S.ctypes.data,pupil.ctypes.data,out.ctypes.data)
  if err:raise ValueError((theta,err))
  margin=min(margin,out[:,:,2].min())
  spots=out[:,:len(w),:2]
  x=spots-(w@spots).mean(axis=0)
  fields.append(np.mean(np.sum(x*x,axis=2)@w))
 return float(np.sqrt(np.mean(fields))*1.e3),float(margin)
def quant(x):
 if not len(x):return {}
 return dict(zip(['q05','median','q95'],map(float,np.quantile(x,[.05,.5,.95]))))
def analyze(key,cloud,groups):
 lens=Prescription(key)
 base=np.sqrt(lens.data['score'])*25.
 v,margin=image(lens,lens.f)
 print(key,'nominal',base,'sparse check',v,'delta',v-base,'clearance',margin)
 assert abs(v-base)<1.e-4 and margin>=-1.e-8
 rows=[];scores=np.full(len(cloud),np.nan);checks=[]
 for j,e in enumerate(cloud):
  S=perturb(lens,e)
  t=lens.check(S)
  a=u=None
  if t<0.:state='crossing'
  else:
   try:
    a,u=image(lens,S)
    if len(checks)<16:checks.append(abs(a-image(lens,S,10,32)[0]))
    state='aperture' if u< -1.e-8 else 'sampled_pass'
    if state=='sampled_pass':scores[j]=a
   except ValueError:state='trace_error'
  rows.append([j,groups[j],state,t,u,a])
 assert max(checks,default=0.)<5.e-4
 with Path('runs/ensemble_'+key+'.csv').open('w',newline='')as f:
  out=csv.writer(f);out.writerow(['id','scramble','status','min_separation_mm','min_sample_clearance_mm','rms_if_traced_um']);out.writerows(rows)
 counts={k:sum(r[2]==k for r in rows)for k in ['crossing','trace_error','aperture','sampled_pass']}
 passing=scores[np.isfinite(scores)]
 summary=dict(nominal_um=base,nominal_test_um=v,checks=len(checks),check_max_diff_um=max(checks,default=None),counts=counts,pass_RMS_um=quant(passing))
 print(key,summary)
 return summary,scores
def run(tags,seed=391701,m=6,repeats=8):
 cloud=np.vstack([ndtri(qmc.Sobol(23,scramble=True,seed=seed+k).random_base2(m))for k in range(repeats)])
 groups=np.repeat(np.arange(repeats),2**m)
 out=dict(method='Scrambled Sobol, centered Gaussian errors, independent physical curvatures via radius and axial spacings, fixed total track',first_seed=seed,per_scramble=2**m,scrambles=repeats,rad_sigma_ppm=10.,spacing_sigma_um=1.,designs={},paired={})
 rs={}
 for key in tags:out['designs'][key],rs[key]=analyze(key,cloud,groups)
 for key in tags[1:]:
  sel=np.isfinite(rs[key]+rs[tags[0]])
  x=rs[key][sel];y=rs[tags[0]][sel]
  if not len(x):continue
  diff=x-y
  result=dict(n=len(x),wins=int(sum(diff<0)),delta_um=quant(diff),mean_squared_error_change_um2=float(np.mean(x*x-y*y)),
   scramble_mean_delta_um=[float(diff[groups[sel]==g].mean())for g in np.unique(groups[sel])])
  out['paired'][key+'_minus_'+tags[0]]=result
  print('paired',key,tags[0],result)
 Path('runs/ensemble_'+'_'.join(tags)+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run(sys.argv[1:])

