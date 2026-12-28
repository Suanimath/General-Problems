"""Independent MTF via linear pupil autocorrelation, including complex registration."""
from model import *
import ctypes as ct
lib=ct.CDLL('./librays.so')
lib.beam.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ct.c_void_p]*4
wl=np.array([.4861327,.5875618,.6562725])*.001
@lru_cache(None)
def absorption(key):
 from prescription import catalog_material
 cat,name=key.split(':',1)
 m=catalog_material(dict(name=name,catalog=cat))
 return np.array([4.*np.pi*float(m.k(float(l*1.e3)))/l for l in wl])
def prescription(z,I,slot=MODE,E=efl,F=fnum,atten=True):
 a=physical(z,I,slot,E,F)
 s=np.zeros((16,8))
 s[:,0]=a[:16];s[:,1]=a[16:32];s[:,2:5]=1.
 s[::2,2:5]=G[I]
 if atten:s[::2,5:8]=[absorption(names[m])for m in I]
 stop=slot-8 if slot>=8 else slot*2
 if slot<8:
  s=np.insert(s,stop,[0.,s[stop-1,1]*(1-a[33]),1.,1.,1.,0.,0.,0.],axis=0)
  s[stop-1,1]*=a[33]
 return s,stop,a[32]
def get(label,atten=True):
 if label=='base':
  p=json.load(open('base.json'));s=[]
  for f in p['surfaces']:
   m=f['material_after'];g=np.ones(3);alpha=np.zeros(3)
   if m!='AIR':
    key=m['catalog']+':'+m['name'];g=G[names.index(key)]
    if atten:alpha=absorption(key)
   s.append(np.r_[0 if f['radius_mm']==None else 1/f['radius_mm'],f['thickness_after_mm'],g,alpha])
  return np.stack(s),p['stop_surface'],p['stop_radius_mm']
 p=json.load(open('models/'+label+'.json'))
 return prescription(*load(label),p['slot'],p['efl'],p['fno'],atten)
def para(s,stop):
 A=1.;B=C=0.;D=1.;n=1.
 for j,row in enumerate(s):
  c,t,g=row[[0,1,3]];P=c*(g-n)
  C-=P*A;D-=P*B
  if j==stop:
   a=A;b=B;X=0.;U=1.
  if j>=stop:
   U-=X*P;X+=t*U/g
  A+=C*t/g;B+=D*t/g;n=g
 return -1/C,a,-X/U
def beam(s,stop,radius,field,w,p,rim=None):
 f=np.ascontiguousarray(s[:,[0,1,2+w,5+w,3]])
 p=np.ascontiguousarray(p,dtype=float)
 out=np.empty((len(p),8))
 if rim is None:rim=np.zeros(len(s))
 code=lib.beam(len(s),stop,len(p),np.deg2rad(field),radius,f.ctypes.data,p.ctypes.data,out.ctypes.data,rim.ctypes.data)
 if code:raise ValueError((code,field,w))
 return out
@lru_cache(None)
def pixels(N):
 t=np.linspace(-1,1,N);x,y=np.meshgrid(t,t);m=x*x+y*y<=1
 return np.column_stack([x[m],y[m]]),m
def path(ray,chief,xpl):
 d=ray[:,:2]-chief[:2]
 h=(d*ray[:,2:4]).sum(1);R=np.hypot(xpl,chief[1])
 q=((d*d).sum(1)-h**2)/R
 return ray[:,4]-chief[4]-h+q/(1.+np.sqrt(1.-q/R))
def correlate(P,axis,lag):
 A=P if axis==0 else P.T
 def val(j):
  if not j:return 1
  return (A[:-j]*A[j:].conj()).sum()/np.vdot(P,P).real
 k=int(np.floor(lag));t=lag-k
 return (1.-t)*val(k)+t*val(k+1)
def mtf(args,N=64,fields=(0,10,20,30),freq=(20.,)):
 s,stop,radius=args;E,a,X=para(s,stop)
 out=np.zeros((len(fields),2,len(freq)),complex);difs=np.zeros_like(out.real)
 pixels_,mask=pixels(N)
 probes=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float)
 p=np.vstack((probes,pixels_))
 rim=np.zeros(len(s));minL=1.e45;err=0.;maxDist=0.
 transmission=np.zeros((len(fields),3));wrms=np.zeros_like(transmission)
 for j,field in enumerate(fields):
  z0=None
  for w in [1,0,2]:
   r=beam(s,stop,radius,field,w,p,rim)
   minL=min(minL,r[:,6].min());err=max(err,r[:,7].max())
   if z0 is None:
    z0=r[0,:2]
    if field:maxDist=max(maxDist,abs(z0[1]/(E*np.tan(np.deg2rad(field)))-1))
   phase=path(r[5:],r[0],X)/wl[w]
   transmission[j,w]=np.mean(r[5:,5]**2);wrms[j,w]=np.std(phase)
   P=np.zeros((N,N),complex);P[mask]=r[5:,5]*np.exp(2j*np.pi*phase)
   lengths=(r[1,3]-r[2,3],r[3,2]-r[4,2])
   for a0,du in enumerate(lengths):
    for k,nu in enumerate(freq):
     f=nu*wl[w]/abs(du)
     otf=correlate(P,a0,(N-1)*f)
     if du>0:otf=otf.conjugate()
     out[j,a0,k]+=otf*np.exp(-2j*np.pi*nu*(r[0,1-a0]-z0[1-a0]))/3
     difs[j,a0,k]+=(2/np.pi)*(np.arccos(f)-f*np.sqrt(1.-f*f))/3
 M=abs(out);loss=np.mean((1-M)**2,axis=(0,1))
 return dict(E=E,fnum=E*a/(2*radius),xpl=X,mtf=M.tolist(),diffraction=difs.tolist(),score=loss.tolist(),min_travel=minL,max_aim=err,max_distortion=maxDist,radii=np.sqrt(rim).tolist(),absorption_only_transmission=transmission.tolist(),wavefront_rms_waves=wrms.tolist())
def report(label,N,fields=(0,10,20,30),freq=(20.,),atten=True,args=None):
 t=time.monotonic();d=mtf(get(label,atten) if args is None else args,N,fields,freq);d.update(fields=fields,freq=freq,N=N)
 print(label,N,'score',d['score'],'time',round(time.monotonic()-t,2))
 print('MTF',np.round(np.array(d['mtf'])[:,:,0].T,7))
 print('diffraction',np.round(np.array(d['diffraction'])[:,:,0].T,7))
 print('min_L',d['min_travel'],'distortion',d['max_distortion'])
 json.dump(d,open(f'runs/auto_{label}_{N}.json','w'),indent=2)
 return d
if __name__=='__main__':
 for t in sys.argv[2:]:report(t,int(sys.argv[1]))
