"""Orthogonal optical error budget in the physical pupil, cross-checked against full ratings."""
from audit import System,pupil
import numpy as np,json,sys
from pathlib import Path
def decompose(label):
 r=json.loads(Path('models/'+label+'.report.json').read_text());lens=System(r)
 pu,w=pupil(16,64);x,y=pu;z=x*0.;rho=x*x+y*y
 modes=np.array([[x,y],[x,-y],[x*y,z],[z,rho-.5],[z,x*x-y*y],[x*(rho-2./3.),y*(rho-2./3.)]])
 def inner(a,b):return np.einsum('...ij,...ij,j->...',a,b,w)
 modes/=np.sqrt(inner(modes,modes))[:,None,None]
 assert np.max(abs(inner(modes[:,None],modes[None])-np.eye(len(modes))))<1.e-12
 rows=[]
 for angle in [0.,1.5,3.]:
  rays=1.e3*np.stack([lens.trace(angle,k,pu)[0]for k in range(3)])
  center=rays@w;rays-=center[:,:,None];center-=center.mean(axis=0)
  proj=inner(rays[:,None],modes[None])
  residual=rays-np.einsum('ij,jkl->ikl',proj,modes)
  values=dict(lateral_colour=(center**2).sum()/3,
              defocus=proj[:,0].mean()**2,chromatic_defocus=np.var(proj[:,0]),
              astigmatism=np.mean(proj[:,1]**2),quadratic_coma=np.sum(proj[:,2:5]**2)/3,
              primary_spherical=np.mean(proj[:,5]**2),remainder=np.mean(inner(residual,residual)))
  rows.append(dict(field_deg=angle,variance_um2=values,components_um=proj.tolist()))
 total={key:float(np.mean([q['variance_um2'][key]for q in rows]))for key in values}
 perc={k:100.*v/sum(total.values()) for k,v in total.items()}
 assert abs(sum(total.values())/400-r['score'])<3.e-10
 c=np.array([1./v if v else 0. for v in lens.R]);n=lens.n[:,1]
 petzval=np.sum(c*(n[1:]-n[:-1])/(n[1:]*n[:-1]))
 h2=(lens.efl*np.tan(np.deg2rad([0,1.5,3.])))**2;V=np.var(h2);Q=np.mean(h2*h2)
 est=1.e3*lens.epd/(4*lens.efl)*abs(petzval)*np.sqrt(V*Q/(2*(4*V+Q)))
 report=dict(field_values=rows,variance_um2=total,percent=perc,projected_score=sum(total.values())/400,petzval_per_mm=petzval,third_order_two_mode_estimate_um=est)
 Path('runs/modes_'+label+'.json').write_text(json.dumps(report,indent=2)+'\n')
 print(label,'score',sum(total.values())/400,'P',petzval,'third order estimate',est,'percent',perc)
if __name__=='__main__':
 for name in sys.argv[1:]:decompose(name)
