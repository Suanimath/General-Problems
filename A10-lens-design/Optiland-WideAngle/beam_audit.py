"""Independent flux, ray geometry and field-by-field quality diagnostics."""
from audit import *
def run(tag):
 r=json.load(open('models/'+tag+'.report.json'));s,stop,R=fixed(r)
 E,a,X=para(s,stop);scene=r['prescription'];ref=np.asarray([x['clear_radius_mm'] for x in scene['surfaces']])
 u,w=np.polynomial.legendre.leggauss(16);az=np.arange(64)*(2*np.pi/64)
 p=np.column_stack([np.outer(np.sqrt((1+u)/2),np.sin(az)).ravel(),np.outer(np.sqrt((1+u)/2),np.cos(az)).ravel()])
 wt=np.repeat(w,64)/(2*64*3)
 theta=np.arange(720)*(2*np.pi/720)
 pupil=np.vstack(([[0.,0.]],p,np.column_stack([np.sin(theta),np.cos(theta)])))
 rows=[];rim=np.zeros(len(s));mintravel=1.e9;mintran=1.;err=0.
 for j,t in enumerate(np.arange(0.,30.001,.25)):
  z=np.array([beam(s,stop,R,t,k,pupil,rim)for k in range(3)])
  mintravel=min(mintravel,float(z[:,:,6].min()));err=max(err,float(z[:,:,7].max()));mintran=min(mintran,float(z[:,:,5].min()**2))
  rays=z[:,1:1025]
  dist=z[1,0,1]/(E*np.tan(np.deg2rad(t)))-1 if t else 0.
  center=(rays[:,:,:2]*wt[None,:,None]).sum(axis=(0,1))
  rms=np.sqrt((((rays[:,:,:2]-center)**2).sum(axis=2)*wt).sum())
  d=np.mean(rays[:,:,5]**2,axis=1)
  y=np.linalg.norm(z[0,0,:2]-z[2,0,:2])*1.e3
  rows.append([t,rms*1.e3,dist*100,y,*d])
 with open('runs/'+tag+'_ray_audit.csv','w') as f:
  print('semi_field_deg,rms_um,distortion_pct,chief_lateral_color_um,transmission_only_F,transmission_only_d,transmission_only_C',file=f)
  np.savetxt(f,np.array(rows),delimiter=',',fmt='%.12g')
 A=np.array(rows)
 rms_ref=np.asarray([x['rms_mm']*1.e3 for x in r['field_metrics']])
 delta=float(abs(A[::40,1]-rms_ref).max());assert delta<1.e-6
 z=ref-np.sqrt(rim)
 result=dict(field_count=len(A),min_ray_path_mm=mintravel,max_stop_error_mm=err,min_nominal_transmission_absorption_only=mintran,maximum_rms_um=float(A[:,1].max()),maximum_distortion_pct=float(abs(A[:,2]).max()),maximum_rms_difference_um=delta,min_nonstop_clearance_mm=float(np.delete(z,stop).min()),surface_clearance_mm=z.tolist())
 print(result);json.dump(result,open('runs/'+tag+'_ray_audit.json','w'),indent=2)
if __name__=='__main__':run(sys.argv[1])
