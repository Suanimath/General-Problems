"""Constrained direct polychromatic MTF optimization.

Each wavelength's OTF is integrated over the overlap of two displaced
circular pupils. The displacement comes from real marginal ray directions.
The reference sphere, spectral chief registration, and amplitude are kept.
"""
from optical import *
from scipy.optimize import minimize
wave=ct.CDLL('./libwave.so')
wave.slope.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*5
wave.spectrum.argtypes=wave.slope.argtypes
wave.attenuation.argtypes=wave.slope.argtypes
class D:
 __array_priority__=1.e5
 def __init__(self,v,j):self.v=np.asarray(v);self.j=np.asarray(j)
 def __add__(self,b):
  if isinstance(b,D):return D(self.v+b.v,self.j+b.j)
  z=self.v+b;return D(z,np.broadcast_to(self.j,z.shape+(self.j.shape[-1],)))
 __radd__=__add__
 def __neg__(self):return D(-self.v,-self.j)
 def __sub__(self,b):return self+(-b)
 def __rsub__(self,b):return -self+b
 def __mul__(self,b):
  if isinstance(b,D):return D(self.v*b.v,self.j*b.v[...,None]+b.j*self.v[...,None])
  return D(self.v*b,self.j*np.asarray(b)[...,None])
 __rmul__=__mul__
 def inv(self):
  z=1./self.v;return D(z,-self.j*(z*z)[...,None])
 def __truediv__(self,b):return self*(b.inv() if isinstance(b,D) else (1./b))
 def __rtruediv__(self,b):return self.inv()*b
 def __getitem__(self,k):return D(self.v[k],self.j[(k if isinstance(k,tuple)else(k,))+(slice(None),)])
 def sqrt(self):
  z=np.sqrt(self.v);return D(z,self.j*(.5/z)[...,None])
 def exp(self):
  z=np.exp(self.v);return D(z,self.j*z[...,None])
 def cos(self):return D(np.cos(self.v),-np.sin(self.v)[...,None]*self.j)
 def sin(self):return D(np.sin(self.v),np.cos(self.v)[...,None]*self.j)
 def acos(self):return D(np.arccos(self.v),-self.j/np.sqrt(1.-self.v**2)[...,None])
 def sum(self,k):return D(self.v.sum(axis=k),self.j.sum(axis=k))
 def ravel(self):return D(self.v.ravel(),self.j.reshape(-1,self.j.shape[-1]))
 def maximum(self,other):
  w=self.v>other.v;return D(np.maximum(self.v,other.v),np.where(w[...,None],self.j,other.j))
def cat(seq):
 s=[t.ravel() for t in seq]
 return D(np.concatenate([a.v for a in s]),np.concatenate([a.j for a in s]))
def ph(x,I,slot):
 full=len(x) in (59,83)
 if full:
  h=x[35:59].reshape(8,3);nd=20./h[:,0];v=h[:,1]/50.;w=h[:,2]/1350.
  indices=np.stack([nd+(nd-1.)*(w+.7*v),nd,nd+(nd-1.)*(w-.3*v)],axis=1)
  z=transfer(x[:33],np.full((8,3),1.65),indices)
 else:z=x[:33];indices=G[I]
 a=physical(z,I,slot,x[33],x[34],indices);X=0.;V=1.;n=1.
 for i in range(16):
  m=indices[i//2,1] if i%2==0 else 1.
  if (slot>=8 and i>=slot-8) or (slot<8 and i>=2*slot):
   V-=a[i]*(m-n)*X;X+=a[16+i]*V/m
  if slot<8 and i==slot*2-1:X+=a[16+i]*(1-a[33])
  n=m
 return np.r_[a,x[33],x[34],-X/V,indices.ravel() if full else np.empty(0),x[59:]]
def geom(x,I,slot):
 a=ph(x,I,slot)
 jac=np.array([ph(x+1.e-24j*v,I,slot).imag*1.e24 for v in np.eye(len(x))]).T
 return D(a,jac)
@lru_cache(None)
def overlap(n,m):
 t,wt=np.polynomial.legendre.leggauss(n);u,wu=np.polynomial.legendre.leggauss(m)
 v,q=np.meshgrid((1.+t)/2,u,indexing='ij')
 w=np.outer(wt/2,wu/2)
 return tuple(np.tile(a.ravel(),2) for a in [v,q,w])+ (np.repeat([1.,-1.],n*m),)
def raw(a,slot,n,alpha,field,p,rows):
 method,ncol={40:(wave.slope,37),64:(wave.spectrum,45),88:(wave.attenuation,53)}[len(a)]
 p=np.ascontiguousarray(p,float);out=np.empty((len(p),rows,ncol))
 code=method(slot,len(p),rows,np.deg2rad(field),a.ctypes.data,n.ctypes.data,alpha.ctypes.data,p.ctypes.data,out.ctypes.data)
 if code:raise ArithmeticError((field,code))
 return out
def convert(out,a,primary=False):
 j=out[...,1:35]@a.j[:34]
 if out.shape[-1] in (45,53):
  block=a.j[40:].reshape(-1,3,a.j.shape[-1])
  if primary:j+=out[...,37:]@block[:,1,:]
  else:
   for k in range(3):j[:,k]+=out[:,k,...,37:]@block[:,k,:]
 return D(out[...,0],j)
def du_nodes(f,n,m):
 v,q,w,sign=overlap(n,m)
 h=f.acos()
 t=h*v;si=t.sin()
 along=(t.cos()-f)*sign
 across=si*np.stack([(q+1)*.5,q])
 # Two asymmetric overlap halves and symmetry about x=0.
 wt=si*si*h*(w*2./np.pi)
 return along,across,wt
def otf(a,slot,indices,absorb,pr,fields,n,m,freq=20.,energy_weights=None):
 rays=pr[:,:,0,:6]
 # shape (field, wavelength, orientation, quadrature)
 sign=np.array([0.,1.])[:,None];coeff=1.-sign
 mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
 du=mt[:,:,None,None]*coeff+ms[:,:,None,None]*sign
 f=(freq*wl[None,:,None,None])/du
 N=int(os.getenv('WIDE_DISCRETE','0'))
 if N:
  from discrete import compressed
  vx,vy,weights,deriv=compressed(f.v[...,0],N,n,m)
  zeros=np.broadcast_to(np.zeros(f.j.shape[-1]),vx.shape+(f.j.shape[-1],))
  px=D(vx,zeros);py=D(vy,zeros)
  w=D(weights,deriv[...,None]*f.j)
 else:
  along,across,w=du_nodes(f,n,m)
  # left point and right point, oriented along the pupil lag
  S=np.array([-1.,1.])[:,None];x=along[:,:,:,None,:]+f[:,:,:,None,:]*S
  y=across[:,:,:,None,:]
  px=x*sign[:,None,:]+y*coeff[:,None,:];py=x*coeff[:,None,:]+y*sign[:,None,:]
 pupil=np.stack([px.v,py.v],axis=-1)
 q=pupil.reshape(len(fields),3,-1,2);r=[]
 for k,theta in enumerate(fields):
  r.append([raw(a.v,slot,indices[t],absorb[t],theta,q[k,t],6) for t in range(3)])
 z=np.array(r).reshape(px.v.shape+(6,-1))
 h=convert(z,a);h.j+=z[...,35,None]*px.j[...,None,:]+z[...,36,None]*py.j[...,None,:]
 ref=rays[:,:,None,None,None,:]
 X=h[...,0]-ref[...,0];Y=h[...,1]-ref[...,1]
 dot=X*h[...,2]+Y*h[...,3]
 R=(a[39]*a[39]+ref[...,1]*ref[...,1]).sqrt()
 rad=(X*X+Y*Y-dot*dot)/R
 opd=h[...,4]-ref[...,4]-dot+rad/(1.+(1.-rad/R).sqrt())
 p=(opd[:,:,:,0,:]-opd[:,:,:,1,:])*(2*np.pi/wl[None,:,None,None])
 p=p-(rays[:,:,1]-rays[:,1:2,1])[:,:,None,None]*coeff*(2*np.pi*freq)
 # Detected-energy normalization by a separate fixed disk quadrature.
 den=pr[:,:,5:,5];weights=grid(1)[1:-3,2] if energy_weights is None else energy_weights
 amp=(den*2.).exp()*weights;energy=amp.sum(2)[:,:,None,None]
 W=w*(h[:,:,:,0,:,5]+h[:,:,:,1,:,5]).exp()/energy/3.
 def reduce(v):return v.sum(3).sum(1)
 re=reduce(W*p.cos());im=reduce(W*p.sin())
 M=(re*re+im*im).sqrt()
 # Decompose every loss squared into optical bandwidth and centred phase residuals.
 # This positive sum of squares gives a stable Gauss-Newton Hessian near focus.
 phi=D(np.arctan2(im.v,re.v),(re.v[...,None]*im.j-im.v[...,None]*re.j)/(M.v**2)[...,None])
 loss=1.-M
 area=1.-reduce(W)
 Q=loss-area
 s=(W*2.*(loss+area)[:,None,:,None]).sqrt()*((p-phi[:,None,:,None])*.5).sin()
 return cat([area,s]),M
class Task:
 def __init__(self,I,slot=MODE,fields=(0,10,20,30),gap=.005,margin=.002,atten=True):
  self.I=I;self.slot=slot;self.fields=fields;self.gap=gap;self.margin=margin
  self.idx=np.ones((3,16));self.idx[:,::2]=G[I].T
  self.absorb=np.zeros((3,16))
  if atten:self.absorb[:,::2]=np.array([absorption(names[k]) for k in I]).T
  self.nodes=np.vstack(([[0.,0.],[0.,1.],[0.,-1.],[1.,0.],[-1.,0.]],grid(1)[1:-3,:2]))
  step=float(os.getenv('WIDE_DSTEP',1.))
  self.extras=tuple(sorted(set(np.arange(step,30.+step*.1,step))-set(fields)))
  self.dlimit=float(os.getenv('WIDE_DLIMIT',.01998));self.stop_clearance=float(os.getenv('WIDE_STOP',0.))
  self.full_stop=bool(int(os.getenv("WIDE_FULLSTOP","0")))
 def evaluate(self,x,n=4,m=4):
  a=geom(x,self.I,self.slot)
  if len(x) in (59,83):self.idx[:,::2]=a.v[40:64].reshape(8,3).T
  else:self.idx[:,::2]=G[self.I].T
  alpha=self.absorb
  if len(x)==83:
   alpha=self.absorb.copy();alpha[:,::2]=a.v[64:].reshape(8,3).T
  p=np.array([[raw(a.v,self.slot,self.idx[w],alpha[w],t,self.nodes,22) for w in range(3)]for t in self.fields])
  pr=convert(p,a)
  other=convert(np.array([raw(a.v,self.slot,self.idx[1],alpha[1],t,self.nodes[:1],6)for t in self.extras]),a,primary=True)
  targets=cat([pr[1:,1,0,1],other[:,0,1]])/(a[37]*np.tan(np.deg2rad([*self.fields[1:],*self.extras])))-1.
  # Larger of the two faces defines the mechanical radius of each blank.
  h=pr[:,:,:5,6:].ravel();h.v=h.v.reshape(-1,16);h.j=h.j.reshape(-1,16,len(x))
  magnify,extra=getattr(self,'blank_buffer',(1.00135,.00015))
  r=h[np.argmax(h.v,axis=0),np.arange(16)].sqrt()*magnify+extra
  R=r[::2].maximum(r[1::2]);R=R[np.arange(16)//2]
  c=a[:16];d=a[16:32]
  if np.any(abs(c.v)*R.v>.99999):raise ArithmeticError('cap')
  def sag(c,y):return c*y*y/(1.+(1.-(c*y)*(c*y)).sqrt())
  radius=-((-R[:-1]).maximum(-R[1:]))
  air=d[:-1]+sag(c[1:],radius)-sag(c[:-1],radius)
  g=self.gap;h0=self.margin
  cap=getattr(self,'cap_limit',.995)
  cons=[d[::2]-(2.+h0),d[1:-1:2]-g,air[::2]-(1.+h0),air[1::2]-g,cap-c*R,cap+c*R,
        d[-1]-(12.+h0),80.-2*h0-d.sum(0),self.dlimit-targets,self.dlimit+targets]
  if self.slot<8:
   i=2*self.slot-1
   cons+=[d[i]*a[33]-sag(c[i],a[32])-.0005,d[i]*(1.-a[33])+sag(c[i+1],a[32])-.0005,a[33]-.0002,.9998-a[33]]
   if self.stop_clearance:
    v=self.stop_clearance
    cons+=[d[i]*a[33]-v,d[i]*(1.-a[33])-v,d[i]*a[33]-sag(c[i],a[32])-v,d[i]*(1.-a[33])+sag(c[i+1],a[32])-v]
    if self.full_stop:
     # Extend a planar stop support beyond the pupil to each adjacent
     # mechanical blank. Spherical sag is monotone, so endpoints suffice.
     cons+=[d[i]*a[33]-sag(c[i],R[i])-v,d[i]*(1.-a[33])+sag(c[i+1],R[i+1])-v]
  kwargs={'energy_weights':self.energy_weights} if hasattr(self,'energy_weights') else {}
  residual,M=otf(a,self.slot,self.idx,alpha,pr,self.fields,n,m,**kwargs)
  return residual,cat(cons),M
def prepare(label,gap=.005,margin=.002):
 p=json.load(open('models/'+label+'.json'));z,i=load(label)
 return Task(i,p['slot'],gap=gap,margin=margin),np.r_[z,p['efl'],p['fno']]
def check(label):
 f,x=prepare(label);t=time.monotonic()
 for n,m in [(3,3),(4,5),(6,7),(8,10),(10,14)]:
  r,c,M=f.evaluate(x,n,m)
  print(label,n,m,'time',round(time.monotonic()-t,3),r.v@r.v/8,np.mean((1.-M.v)**2),c.v.min(),M.v.T)
  t=time.monotonic()
 r,c,M=f.evaluate(x)
 for q in np.random.default_rng(812).normal(size=(4,35)):
  q[33:]=0.
  eps=1.e-6
  p=f.evaluate(x+eps*q);n=f.evaluate(x-eps*q)
  for base,p1,p2 in zip((r,c,M),p,n):
   num=(p1.v-p2.v)/(2*eps);pred=base.j@q
   print('derivative',np.linalg.norm(num-pred)/np.linalg.norm(num),np.max(abs(num-pred)))
if __name__=='__main__':check(sys.argv[1])
