"""Common-cap optical continuation in a centered eight-element objective."""
from polish import *
import optimize
bulk=json.loads(Path('runs/bulk_power.json').read_text())['known']
optimize.absorption=lambda key:np.array(bulk[key])

def join(x,I,index):
 k=2*index+1
 q=x.copy();d=x[16+k]
 n=G[I[index],1];m=G[I[index+1],1]
 p=(1.-n)*x[k]/100.;s=(m-1.)*x[k+1]/100.
 # Preserve the C entry of the former two-cap matrix.
 c=(p+s-d*p*s)/(m-n)
 q[k]=q[k+1]=100.*c;q[16+k]=0.
 return q,c

class Contact(Task):
 def __init__(self,I,slot,index,gap=.05,margin=.003):
  super().__init__(I,slot,gap=gap,margin=margin)
  self.index=index;self.hold_nominal=True
  self.dlimit=.019935;self.stop_clearance=.02;self.full_stop=not bool(int(os.getenv("BRANCH_CONE","0")))
 def collapse(self,x):
  k=2*self.index+1;y=x.copy()
  if len(x)==59:
   h=35+3*self.index
   y[k+1]=x[k]*(20./x[h+3]-1.)/(20./x[h]-1.)
  else:y[k+1]=x[k]
  y[16+k]=0.
  return y
 def evaluate(self,x,n=4,m=4):
  k=2*self.index+1
  assert k!=2*self.slot-1
  a=geom(self.collapse(x),self.I,self.slot)
  if len(x)==59:
   u=35+3*self.index;v=u+3
   na=20./x[u]-1.;nb=20./x[v]-1.
   a.j[:,k]+=nb/na*a.j[:,k+1]
   a.j[:,u]+=x[k]*20.*nb/(na*x[u])**2*a.j[:,k+1]
   a.j[:,v]-=x[k]*20./(na*x[v]**2)*a.j[:,k+1]
   self.idx[:,::2]=a.v[40:].reshape(8,3).T
  else:
   a.j[:,k]+=a.j[:,k+1]
   self.idx[:,::2]=G[self.I].T
  a.j[:,k+1]=0.;a.j[:,16+k]=0.
  p=np.array([[raw(a.v,self.slot,self.idx[w],self.absorb[w],t,self.nodes,22) for w in range(3)]for t in self.fields])
  pr=convert(p,a)
  other=convert(np.array([raw(a.v,self.slot,self.idx[1],self.absorb[1],t,self.nodes[:1],6)for t in self.extras]),a,primary=True)
  targets=cat([pr[1:,1,0,1],other[:,0,1]])/(a[37]*np.tan(np.deg2rad([*self.fields[1:],*self.extras])))-1.
  h=pr[:,:,:5,6:].ravel();h.v=h.v.reshape(-1,16);h.j=h.j.reshape(-1,16,len(x))
  r=h[np.argmax(h.v,axis=0),np.arange(16)].sqrt()*1.00135+.00015
  R=r[::2].maximum(r[1::2]);R=R[np.arange(16)//2]
  # Both glasses share a cylindrical envelope.
  j=k-1+np.argmax(R.v[k-1:k+3]);ids=np.arange(16);ids[k-1:k+3]=j;R=R[ids]
  c=a[:16];d=a[16:32]
  if np.any(abs(c.v)*R.v>.99999):raise ArithmeticError('cap')
  def sag(c,y):return c*y*y/(1.+(1.-(c*y)*(c*y)).sqrt())
  radius=-((-R[:-1]).maximum(-R[1:]))
  air=d[:-1]+sag(c[1:],radius)-sag(c[:-1],radius)
  g=self.gap;h0=self.margin
  sel=np.delete(np.arange(1,15,2),self.index)
  cons=[d[::2]-(2.+h0),d[sel]-g,air[::2]-(1.+h0),air[sel]-g,.995-c*R,.995+c*R,
        d[-1]-(12.+h0),80.-2*h0-d.sum(0),self.dlimit-targets,self.dlimit+targets]
  if self.slot<8:
   i=2*self.slot-1;v=self.stop_clearance
   cons+=[d[i]*a[33]-v,d[i]*(1.-a[33])-v,d[i]*a[33]-sag(c[i],a[32])-v,d[i]*(1.-a[33])+sag(c[i+1],a[32])-v]
   cons+=[d[i]*a[33]-sag(c[i],R[i])-v,d[i]*(1.-a[33])+sag(c[i+1],R[i+1])-v]
  if getattr(self,'geo',False):
   weights=grid(1)[1:-3,2]
   pos=pr[:,:,5:,:2]
   centroid=(pos*weights[:,None]).sum(2).sum(1)/3.
   r=(pos-centroid[:,None,None,:])*np.sqrt(weights[:,None]/12.)/.01611
   mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
   signs=np.array([0.,1.])
   width=mt[:,:,None]*(1.-signs)+ms[:,:,None]*signs
   bw=(20.*4./np.pi*wl[:,None]/width).sum(1)/3.
   residual=cat([r,bw]);M=1.-bw
  else:residual,M=otf(a,self.slot,self.idx,self.absorb,pr,self.fields,n,m)
  return residual,cat(cons),M

def collapsed(x,I,slot,index):
 import optical
 optical.absorption=optimize.absorption
 s,stop,R=prescription(x[:33],I,slot,x[33],x[34],True)
 k=2*index+1+int(slot<8 and 2*index+1>=2*slot)
 assert abs(s[k,1])<1.e-12 and abs(s[k+1,0]-s[k,0])<1.e-12
 return np.delete(s,k,axis=0),stop-int(k<stop),R
def check(src,key,index):
 cfg=json.load(open('models/'+src+'.json'))
 z,I=load(src);x=np.r_[z,cfg['efl'],cfg['fno']]
 slot=cfg['slot'];x,c=join(x,I,index);print('joined',index,c)
 job=Contact(I,slot,index);r,g,M=job.evaluate(x,4,5)
 print('seed',loss(r),g.v.min())
 if os.getenv('BRANCH_GEO'):
  job.geo=True
  x=run(job,x,4,4,115,23.52,3.8,0);x=job.collapse(x)
  job.geo=False
 for n,m,it in [(4,5,54),(6,7,48),(7,8,30)]:
  x=run(job,x,n,m,it,23.52,3.8,0);x=job.collapse(x)
 r,g,M=job.evaluate(x,8,9)
 y=collapsed(x,I,slot,index)
 d=mtf(y,256)
 print('final',loss(r),g.v.min(),d['score'],np.min(d['absorption_only_transmission']),d['min_travel'])
 assert key.startswith('branch_')
 save(key,x[:33],I,slot,x[33],x[34],contact_after_element=index+1,predicted=loss(r),margin=float(g.v.min()))
 Path('runs/'+key+'_256.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':check(sys.argv[1],sys.argv[2],int(sys.argv[3]))
