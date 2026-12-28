"""Physical preview of an air-stop 3+5 or 4+4 candidate before CLI review."""
from branch_refine import *
from branch_cone import certificate
import distortion,resource
from itertools import combinations

def check(key):
 assert key.startswith('branch_')
 cfg=json.loads(Path('models/'+key+'.json').read_text());args=get(key)
 s,h,a=args;assert h in (6,8)
 d0=json.loads(Path('runs/'+key+'_256.json').read_text())
 d1=mtf(args,512)
 Path('runs/'+key+'_512.json').write_text(json.dumps(d1,indent=2)+'\n')
 m=float(np.max(abs(np.array(d1['mtf'])-np.array(d0['mtf']))))
 R=np.linspace(0.,30.,121)
 # Full 16 x 64 disk is needed for a polychromatic two-axis
 # centroid. Half-pupil quadratures only suffice for even integrands.
 radial,weight=np.polynomial.legendre.leggauss(16)
 angle=np.arange(64)*(2*np.pi/64)
 rho=np.sqrt(.5*(1.+radial))
 nodes=np.column_stack([np.outer(rho,np.cos(angle)).ravel(),
       np.outer(rho,np.sin(angle)).ravel(),np.repeat(weight/128.,64)])
 assert abs(nodes[:,2].sum()-1.)<1.e-13
 az=np.arange(720)*2*np.pi/720
 pts=np.vstack([nodes[:,:2],[0.,0.],np.stack([np.cos(az),np.sin(az)],axis=1)])
 rim=np.zeros(len(s));minL=100.;rows=[];err=0.;trans=1.;mean=1.
 for t in R:
  ray=np.array([beam(s,h,a,t,w,pts,rim)for w in range(3)])
  minL=min(minL,ray[:,:,6].min());err=max(err,ray[:,:,7].max());trans=min(trans,(ray[:,:,5]**2).min())
  p=ray[:,:len(nodes),:2];c=(p*nodes[:,2,None]).sum(1).mean(0)
  rms=np.sqrt((((p-c)**2).sum(2)*nodes[:,2]).sum(1).mean())*1000.
  tx=(ray[:,:len(nodes),5]**2*nodes[:,2]).sum(1)
  mean=min(mean,tx.min())
  rows.append([t,rms,*tx])
 np.savetxt('runs/'+key+'_preview.csv',rows,header='field_deg,rms_um,T_F,T_d,T_C',delimiter=',',comments='',fmt='%.12g')
 raw=1.001*np.sqrt(rim);raw[h]=a
 if 'fixed_face_radii_mm' in cfg:
  clear=np.insert(np.array(cfg['fixed_face_radii_mm']),h,a)
  assert np.min(clear-np.sqrt(rim))>=-1.e-9
  raw=clear
 mech=np.insert(np.repeat(np.max(np.delete(raw,h).reshape(8,2),1),2),h,a)
 z=np.r_[0.,np.cumsum(s[:,1])[:-1]]
 def sag(i,y):
  c=s[i,0]
  assert abs(c*mech[i])<1.
  return c*y*y/(1.+np.sqrt(1.-(c*y)**2))
 gaps=[]
 for u,v in combinations(range(len(s)),2):
  y=min(mech[u],mech[v])
  dt=z[v]-z[u]
  gaps.append((dt+min(0.,sag(v,y)-sag(u,y)),u,v))
 holder=certificate(key)
 b=holder['outer_flat_start'];bmax=holder['outer_radius'];lm,hm=holder['bevel_slopes']
 assert mech[h-1]<=b
 other=[]
 for l in range(len(s)):
  if abs(l-h)<=1 or mech[l]<a:continue
  sag_max=sag(l,min(mech[l],bmax))
  other.append(z[h]-z[l]-max(0.,sag_max) if l<h else z[l]-z[h]+min(0.,sag_max)-hm*(b-a))
 assert min(other)>0.
 old=Path('runs/'+key+'_distortion.json')
 D=json.loads(old.read_text()) if old.exists() else distortion.check(key)
 report=dict(key=key,slot=cfg['slot'],score=d0['score'][0],dense=d1['score'][0],dense_change=m,
      field_count=len(R),rays_per_color=len(pts),max_rms_um=np.array(rows)[:,1].max(),mean_T_min=mean,ray_T_min=trans,
      min_ray_segment_mm=minL,max_stop_error_mm=err,mech_radii_mm=mech.tolist(),minimum_cap_pair_mm=min(gaps),
      minimum_nonstop_pair_mm=min(g for g in gaps if h not in g[1:]),minimum_remote_caps_mm=min(other),
      support_lower_bounds=[holder['previous_lower_bound'],holder['next_lower_bound']],
      max_distortion_percent=D['max_absolute_distortion_pct'],peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 print(key,'preview',report,flush=True)
 Path('runs/'+key+'_preview.json').write_text(json.dumps(report,indent=2)+'\n')
 assert min(gaps)[0]>0 and err<1.e-7 and minL>0. and m<.005 and D['max_absolute_distortion_pct']<2.
if __name__=='__main__':
 for key in sys.argv[1:]:check(key)
