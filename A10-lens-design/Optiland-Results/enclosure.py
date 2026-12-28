"""Outward-rounded, one-parameter d-line chief-ray distortion check.
Run from a copy of the project with NumPy, SciPy and an IEEE-754 C++17 compiler.
"""
from pathlib import Path
import ctypes as ct,sys,subprocess,json,time,math,tempfile
import numpy as np
from chief import Meridian,HERE
def compile_lib(tmp):
 flags=['-O3','-fno-fast-math','-ffp-contract=off','-frounding-math','-std=c++17','-Wall','-Wextra','-fPIC','-shared']
 dest=Path(tmp)/'chief.so'
 subprocess.run(['g++',*flags,str(HERE/'enclose.cpp'),'-o',str(dest)],check=True)
 lib=ct.CDLL(str(dest));fun=lib.enclose
 fun.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double,ct.c_void_p]
 fun.restype=ct.c_int
 return fun
def check_one(fun,tag,override=None):
 category,key=tag.split('/');model=Meridian(category,key);r=model.data
 p=r['prescription'];s=p['surfaces']
 glass={u['front_surface']:u['refractive_indices_FdC'][1] for u in r['geometry']['elements']}
 lens=np.array([[u['radius_mm']or 0.,u['thickness_after_mm'],glass.get(j,1.),u['clear_radius_mm']]for j,u in enumerate(s)],dtype=np.float64)
 deg=int(model.fields[-1]);assert deg==model.fields[-1]
 model.evaluate(math.radians(deg));stop=p['stop_surface']
 end=float(model.stop_momentum[0])*1.000005
 ppm=override if override else round(model.limit*1.e6)
 q=np.zeros(16,np.float64)
 start=time.monotonic()
 ret=fun(len(lens),stop,lens.ctypes.data,deg,ppm,end,q.ctypes.data)
 print(key,'code',ret,'intervals',q[6:11].tolist(),'sec',round(time.monotonic()-start,4),'point',q[11:16].tolist())
 if ret not in (1,2):raise ValueError(('unresolved enclosure',ret,q))
 info=dict(sha256=model.sha,challenge=category,key=key,limit_ppm=ppm,max_field_deg=deg,p_domain=[0.,end],result='enclosed'if ret==1 else 'counterexample',efl_interval_mm=q[:2].tolist(),required_slope=q[2:4].tolist(),end_slope=q[4:6].tolist(),boxes=int(q[6]),max_depth=int(q[7]),accepted=int(q[8]),splits=int(q[9]))
 if ret==1:
  assert q[10]>0. and q[4]>q[3] and q[8]==q[9]+1
  info.update(lower_d_slope_dp=q[10])
 else:
  assert q[12]>0. and q[13]<q[2] and (q[14]>ppm*1e-6 or q[15]<-ppm*1e-6)
  deg0=math.degrees(math.atan((q[12]+q[13])/2))
  v=model.evaluate(math.radians(deg0))[0][0]
  assert abs(v-(q[14]+q[15])/2)<1.e-9 and abs(v)>ppm*1.e-6
  info.update(witness_p=q[11],witness_slope=q[12:14].tolist(),witness_angle_approx_deg=deg0,witness_signed_distortion=q[14:16].tolist(),forward_value=v)
 out=HERE/'runs'/(key+'_enclosure'+(str(override)if override else '')+'.json')
 out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
 return ret
if __name__=='__main__':
 with tempfile.TemporaryDirectory()as tmp:
  fun=compile_lib(tmp)
  for tag in sys.argv[1:]:
   k,_,q=tag.partition('@')
   check_one(fun,k,int(q)if q else None)

