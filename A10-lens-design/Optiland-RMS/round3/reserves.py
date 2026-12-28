"""Keep an explicit manufacturing reserve and optionally join the 4th and 5th elements."""
from fine import *
from pathlib import Path
import subprocess
def build():
 s=Path("fine.cpp").read_text().replace("fnum=4.07998;","fnum=z[26];")
 s=s.replace(" for(int i=0;i<12;i++){\n double R=i==11?", " if(z[27]>0)r[6]=r[7]=r[8]=r[9]=max(r[7],r[8]);\n for(int i=0;i<12;i++){\n double R=i==11?")
 s=s.replace("i%2?1:glass[i/2*3+k];","i%2?1:glass[i/2*3+k];\n if(z[27]>0)n[k][8]=1.6;")
 s=s.replace("*1.00122+.0003;","*z[28]+z[29];")
 assert 'r[9]=max' in s and 'n[k][8]=1.6;' in s and 'z[29]' in s
 Path("reserve.cpp").write_text(s)
 subprocess.run(["g++","-march=native","-O3","-fno-math-errno","-fPIC","-shared","reserve.cpp","-o","libreserve.so"],check=True)
@lru_cache(None)
def reserve_lib():
 L=ct.CDLL('./libreserve.so')
 L.signedCalc.argtypes=lib.calc.argtypes
 return L
def preset(x,cement):
 x=x.copy()
 if cement:x[8]=x[7];x[19]=0.
 return x
def trace(x,g,k,cfg):
 p,it=grid(k)
 gap=cfg['gap'];guard=cfg['reserve'];cement=cfg['cement']
 z=np.r_[preset(x,cement),cfg['fno'],float(cement),cfg.get('rim_scale',1.00122),cfg.get('rim_extra',.0003)]
 assert z.shape==(30,) and g.shape==(6,3)
 y=np.empty(len(p)*30+46);a=np.empty(26)
 g=np.ascontiguousarray(g,dtype=float)
 ret=reserve_lib().signedCalc(z.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),it,y.ctypes.data,a.ctypes.data)
 if not ret:y[:-41]=1.;y[-41:]=-10.;return y,a
 sl=y[-41:-1]
 for i in range(12):
  if i==7 and cement:sl[21:23]=1.
  elif i%2==1 and i!=11:sl[3*i:3*i+2]-=gap-.0002
  else:
   sl[3*i]-=guard-.00015
   if i!=11:sl[3*i+1]-=guard-.00045
 sl[38]-=2*guard-.0003
 return y,a
def run(src,dst,gap,guard,cement,fno,fixed_efl=None):
 assert MODE>=6
 z,I=load(src);g=G[I]
 x=np.r_[z,json.load(open(src+'.json'))['efl']]
 cfg=dict(gap=gap,reserve=guard,cement=bool(cement),fno=fno,slot=MODE,ids=[names[i] for i in I])
 fun=lambda z,g,k:trace(z,g,k,cfg)
 cfg.update(rim_scale=float(os.getenv("RIM_SCALE","1.001003")),rim_extra=float(os.getenv("RIM_EXTRA",".00001")))
 x=preset(x,cement)
 if fixed_efl is None:emin,emax=49.5+guard,50.499
 else:
  assert 49.5 < fixed_efl < 50.5
  emin=emax=x[25]=fixed_efl
  cfg["fixed_efl"]=fixed_efl
 for k,n in [(7,85),(8,70),(14,32)]:
  x=polish(x,g,k,n,fun,[8,19] if cement else [],emin,emax)
  x=preset(x,cement)
  y,a=fun(x,g,14)
  v=np.linalg.norm(y[:-41])*1.e3;m=y[-41:-1].min()
  print('reserve',k,v,m,'gaps',a[13:23:2].round(6))
 assert m>-5e-6 and v<.5
 cfg.update(z=x[:25].tolist(),efl=x[25],proxy_um=v,grid=14,margin=m)
 json.dump(cfg,open(dst+'.json','w'))
if __name__=='__main__':
 if sys.argv[1]=='build':build()
 else:run(sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7]) if len(sys.argv)>7 else None)
