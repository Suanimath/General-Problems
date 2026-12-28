"""Verify an exact symplectic relation for actual sagittal and tangential pupils.

Object canonical coordinates are launch coordinates at z=0 and
transverse direction cosines.  Output coordinates are sensor position
and transverse direction cosines.  The C++ tracer is compiled in a
separate module, instrumented to expose the two launch coordinates.
"""
import subprocess, csv
from branch_refine import *
from numpy.polynomial.legendre import leggauss

def instrument():
 src=Path('rays.cpp').read_text()
 old='o[4]=opl;o[5]=exp(-.5*att);'
 assert src.count(old)==1
 src=src.replace(old,'o[4]=x;o[5]=y;')
 proc=subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fno-math-errno','-x','c++','-','-o','branch_launch.so'],input=src,text=True,check=True)
 so=ct.CDLL('./branch_launch.so')
 so.beam.argtypes=optical.lib.beam.argtypes
 return so

def rotated(trace,args,p,w,u):
 # Rotate the requested input direction p to the tracer's meridian.
 s,stop,radius=args;v=np.hypot(*p)
 a=np.array([[p[1],-p[0]],[p[0],p[1]]])/v if v>0 else np.eye(2)
 local=np.ascontiguousarray(u@a.T,dtype=float)
 out=np.empty((len(u),8));rim=np.zeros(len(s));f=np.ascontiguousarray(s[:,[0,1,2+w,5+w,3]])
 code=trace.beam(len(s),stop,len(u),np.arcsin(v),radius,f.ctypes.data,local.ctypes.data,out.ctypes.data,rim.ctypes.data)
 if code:raise ValueError((code,v,w))
 return out[:,:6].reshape(-1,3,2)@a

def decomposition(trace,args,field,w,index,n=22):
 p=np.array([0.,np.sin(np.deg2rad(field))]);e=np.eye(2)[index]
 t,W=leggauss(n);u=t[:,None]*e
 ext=np.array([-e,e,np.zeros(2)])
 ref=rotated(trace,args,p,w,ext)
 delta=ref[1]-ref[0]
 # The incident height is integrated along a diameter on a fixed stop.
 # Signed delta outgoing direction is negative in the nominal objective.
 dv,dq=delta[1,index],delta[2,index]
 def derivative(hp,ht):
  h=e*hp
  a=np.vstack([u,ext[2]])
  d=(rotated(trace,args,p+h,w,a)-rotated(trace,args,p-h,w,a))/(2.*hp)
  c=(rotated(trace,args,p,w,u+e*ht)-rotated(trace,args,p,w,u-e*ht))/(2.*ht)
  J0=d[-1,0,index]
  duX=c[:,0];duV=c[:,1];dpX=d[:-1,0];dpV=d[:-1,1]
  corr1=W@np.sum(duX*dpV,axis=1)
  corr2=-W@np.sum(duV*(dpX-J0*e),axis=1)
  err=np.sum(duX*dpV-duV*dpX,axis=1)-c[:,2,index]
  return J0,corr1,corr2,np.max(abs(err))
 J0,a,b,err=derivative(2.e-6,2.e-5)
 J1,c,d,_=derivative(1.e-6,1.e-5)
 assert J0>0 and dv<0 and dq>0
 width=(dq-a-b)/J0
 return dict(field_deg=field,wavelength_um=wl[w]*1000.,direction=('S','T')[index],
       launch_width_mm=dq,image_height_derivative_mm=J0,no_aberration_du=dq/J0,measured_du=-dv,
       position_correction_mm=a,angle_correction_mm=b,corrected_du=width,
       relative_ideal_error=abs(dq/J0+dv)/(-dv),relative_corrected_error=abs(width+dv)/(-dv),
       differential_residual_mm=err,finite_step_error=abs(width-(dq-c-d)/J1))
def run(trace,key):
 assert key.replace('_','').isalnum()
 prefix=key if key.startswith('branch_') else 'branch_'+key
 args=get(key);rows=[decomposition(trace,args,t,w,k)for t in (0,10,20,30)for w in (0,1,2)for k in (1,0)]
 with open('runs/'+prefix+'_invariant.csv','w',newline='') as handle:
  wr=csv.DictWriter(handle,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 q={k:max(row[k]for row in rows)for k in ('relative_ideal_error','relative_corrected_error','differential_residual_mm','finite_step_error')}
 assert q['relative_corrected_error']<2.e-6
 print(key,q,flush=True)
 Path('runs/'+prefix+'_invariant.json').write_text(json.dumps(q,indent=2)+'\n')
if __name__=='__main__':
 trace=instrument()
 for key in sys.argv[1:]:run(trace,key)
