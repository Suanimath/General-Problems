"""Use image-plane direction-cosine bandwidth to choose among sub-leaderboard RMS solutions."""
from reserves import *
def expand_lib():
 s=Path('reserve.cpp').read_text().replace("int m=0;","int m=0,tidx=26;")
 s=s.replace(' if(k==1&&j==0)chief=q.y;',""" if(j==N-4)info[tidx]=q.v;
 if(j==N-3){info[tidx]=abs(q.v-info[tidx]);tidx++;}
 if(j==N-2)info[tidx]=q.u;
 if(j==N-1){info[tidx]=abs(q.u-info[tidx]);tidx++;}
 if(k==1&&j==0)chief=q.y;""")
 assert 'tidx=26' in s and 'tidx++' in s
 Path('band.cpp').write_text(s)
 subprocess.run(['g++','-march=native','-O3','-fPIC','-shared','-fno-math-errno','band.cpp','-o','libband.so'],check=True)
@lru_cache(None)
def get_lib():
 L=ct.CDLL('./libband.so');L.signedCalc.argtypes=lib.calc.argtypes;return L
@lru_cache(None)
def pupils(k):
 p,it=grid(k);return np.vstack([p,[1.,0.,0.],[-1.,0.,0.]]),it
def bandwidth(x,g,k,cfg):
 p,it=pupils(k)
 z=np.r_[preset(x,cfg['cement']),float(cfg['cement']),cfg.get('rim_scale',1.00122),cfg.get('rim_extra',.0003)]
 assert z.shape==(30,) and g.shape==(6,3)
 y=np.empty(len(p)*30+46);a=np.empty(56)
 ret=get_lib().signedCalc(z.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),it,y.ctypes.data,a.ctypes.data)
 if not ret:return np.r_[0.,2.,np.full(40,-1.)]
 # Uniform circular-pupil autocorrelation at 100 lp/mm. Direction cosine extent sets the cutoff.
 diam=a[26:].reshape(5,3,2)
 r=np.minimum(1.,.1*np.array([.4861327,.5875618,.6562725])[None,:,None]/np.maximum(1.e-8,diam))
 ideal=2./np.pi*(np.arccos(r)-r*np.sqrt(1-r*r))
 sl=y[-41:-1]
 guard=cfg['reserve'];gap=cfg['gap']
 for i in range(12):
  if i==7 and cfg['cement']:sl[21:23]=1.
  elif i%2==1 and i!=11:sl[3*i:3*i+2]-=gap-.0002
  else:
   sl[3*i]-=guard-.00015
   if i!=11:sl[3*i+1]-=guard-.00045
 sl[38]-=2*guard-.0003
 return np.r_[ideal.mean(),y[:-41]@y[:-41]*1e6,sl]
def improve(x,g,cfg,k,budget,maxiter):
 skip=[0,23]+([8,19] if cfg['cement'] else [])
 idx=np.delete(np.arange(27),skip)
 sc=np.r_[[1.]*12,[2.5]*11,1.,.5,.5,.12][idx]
 def geom(v):
  z=x.copy();z[idx]+=v*sc
  return preset(z,cfg['cement'])
 @lru_cache(512)
 def ev(key):
  v=np.frombuffer(key,dtype=np.float64)
  y=bandwidth(geom(v),g,k,cfg)
  y[0]*=-100.;y[1]=100*(budget**2-y[1])
  return y
 @lru_cache(1)
 def jac(key):
  v=np.frombuffer(key,dtype=np.float64);h=7.e-7
  return np.column_stack([(ev((v+t).tobytes())-ev((v-t).tobytes()))/(2*h)for t in h*np.eye(len(v))])
 ub=np.r_[[.4]*12,[1.2]*11,1.,.4,.9,1.5][idx]
 lb=-ub.copy()
 lb[-2:]=([49.5+cfg['reserve'],3.9205]-x[-2:])/sc[-2:]
 ub[-2:]=([50.49,4.07998]-x[-2:])/sc[-2:]
 res=minimize(lambda v:ev(v.tobytes())[0],np.zeros(len(idx)),method='SLSQP',
  jac=lambda v:jac(v.tobytes())[0],bounds=list(zip(lb,ub)),
  constraints=[dict(type='ineq',fun=lambda v:ev(v.tobytes())[1:],jac=lambda v:jac(v.tobytes())[1:])],
  options=dict(maxiter=maxiter,ftol=3e-11))
 z=geom(res.x)
 q=bandwidth(z,g,14,cfg)
 print(k,res.message,res.nit,'estimated',q[0],'rms',q[1]**.5,'margin',q[2:].min(),'efl,f/#',z[25:])
 return z
def optimize_band(label,out,budget):
 conf=json.load(open(label+'.json'))
 z,I=load(label);g=G[I]
 cfg=dict(cement=conf.get('cement',False),gap=conf.get('gap',.0002),reserve=conf.get('reserve',.00045),slot=MODE,ids=conf['ids'])
 x=np.r_[z,conf['efl'],conf['fno']]
 x[25]=max(49.5+cfg['reserve'],x[25])
 for k,n in [(7,98),(13,75),(8,42),(14,25)]:
  t=improve(x,g,cfg,k,budget,n)
  v=bandwidth(t,g,14,cfg)
  if v[2:].min()>-5.e-6 and v[1]<(budget+.00015)**2:x=t
 q=bandwidth(x,g,14,cfg)
 assert q[2:].min()>-1e-5 and q[1]<.1751**2
 json.dump(dict(cfg,z=x[:25].tolist(),efl=x[25],fno=x[26],proxy_um=q[1]**.5,diameter_estimate=q[0],margin=q[2:].min(),grid=14),open(out+'.json','w'))
if __name__=='__main__':
 assert MODE==11
 if sys.argv[1]=='build':expand_lib()
 else:optimize_band(sys.argv[1],sys.argv[2],float(sys.argv[3]))
