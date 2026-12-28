from pairs import *
from scipy.spatial import ConvexHull
code=src.replace('double *z,double *glass','double *z,double *glass').replace('double z[25],info[26];','double z[25],info[26],glass[18];').replace('if(!calc(z,G+18*row', '''
 for(int m=0;m<6;m++){
   double a=Z[43*row+25+3*m]+(idx==26+3*m?2e-7:0.);
   double b=Z[43*row+26+3*m]+(idx==27+3*m?2e-7:0.);
   double c=Z[43*row+27+3*m]+(idx==28+3*m?2e-7:0.);
   double nd=20/a;
   glass[3*m]=nd+(nd-1)*(c/1350+0.70*b/50);
   glass[3*m+1]=nd;
   glass[3*m+2]=nd+(nd-1)*(c/1350-0.30*b/50);
   z[2*m]*=.65/(nd-1);z[2*m+1]*=.65/(nd-1);
   z[12+2*m]*=nd/1.65;
 }
 if(!calc(z,glass''').replace('Z[25*row+i]','Z[43*row+i]')
fn=cp.RawKernel(code,'residual',options=('--std=c++17',))
f,d,c=G.T
rare=np.where(((d-c)/(f-c)>.309)|(d>2.11))[0]
regular=np.setdiff1d(ok,rare)
def unpack(x):
 g=invcoords(x[:,25:].reshape(-1,3)).reshape(-1,6,3)
 return transport(x[:,:25],np.full_like(g,1.65),g),g
def flow(z,I,schedule,label="continuous",fixed=None,ordinary=True):
 h=coords(G[regular if ordinary else ok])
 eq=cp.asarray(ConvexHull(h).equations)
 normals=eq[:,:3].copy()
 q=cp.asarray(h)
 if I is None:x=cp.asarray(z)
 else:
  zp=transport(z,G[I],np.full_like(G[I],1.65))
  x=cp.asarray(np.column_stack((zp,coords(G[I]).reshape(-1,18))))
 if fixed is None:fixed=np.isin(I,rare) if ordinary else np.zeros((len(x),6),bool)
 fix=cp.asarray(fixed)
 frozen=fix.repeat(3,axis=1)
 
 B=len(x);ar=cp.arange(B)
 eye=cp.diag(cp.array([1.]*12+[.08]*12+[1.]+[.65]*18))
 def penalty(t,jac):
  a=t[:,25:].reshape(B*6,3)
  v=cp.maximum(a@normals.T+eq[:,3],0.)
  v*=~fix.reshape(-1,1)
  dist=(a*a).sum(1)[:,None]+(q*q).sum(1)-2*a@q.T
  j=cp.argmin(dist,axis=1)
  diff=(a-q[j])*(~fix.reshape(-1,1))
  cost=coef**2*cp.sum(v*v,axis=1)+mu2**2*cp.sum(diff*diff,axis=1)
  if jac:
   grad=coef**2*(v@normals)+mu2**2*diff
   hess=coef**2*((v>0.).astype(cp.float64)@products).reshape(B,6,3,3)+mu2**2*cp.eye(3)
   return cost.reshape(B,6).sum(1),grad.reshape(B,18),hess
  return cost.reshape(B,6).sum(1)
 products=(normals[:,:,None]*normals[:,None,:]).reshape(-1,9)
 ix=cp.arange(25,43).reshape(6,3)
 for k,mu,coef,mu2,steps,*beta in schedule:
  p,it=grid(k);it+=round((1-beta[0])*100)*10000 if beta else 0;p=cp.asarray(p);n=len(p)
  def evaluate(t,r):
   y=cp.empty((B,r,n*30+46),dtype=cp.float64)
   fn(((B*r+63)//64,),(64,),(t,q,p,np.int32(n),np.int32(it),y,np.int32(r),np.int32(B),np.float64(mu)))
   return y
  lam=cp.full(B,2e-8)
  for l in range(steps):
   pace(cp)
   y=evaluate(x,44)
   f=y[:,:1];J=(y[:,1:]-f)*5.e6
   J[:,25:,:]*=(~frozen[:,:,None])
   H=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=J@f.transpose(0,2,1)
   pen,grad,hess=penalty(x,True)
   H[:,ix[:,:,None],ix[:,None,:]]+=hess
   rhs[:,25:,0]+=grad
   dx=cp.linalg.solve(H,rhs).reshape(B,43)
   trial=x-dx
   new=evaluate(trial,1)
   before=(f*f).sum(axis=(1,2))+pen;after=(new*new).sum(axis=(1,2))+penalty(trial,False)
   take=after<before
   x=cp.where(take[:,None],trial,x)
   lam=cp.clip(lam*cp.where(take,.55,5.),1.e-15,.1)
  costs=cp.sqrt(cp.where(take,after,before)).get()*1000
  print('flow',mu2,np.nanquantile(costs,[0,.1,.5]),flush=True)
  if mu2==0:np.savez(label+".npz",x=x.get(),c=costs,fixed=fixed)

 xx=x.get()
 ids=ok[cKDTree(coords(G[ok])).query(xx[:,25:].reshape(B,6,3))[1]]
 return transport(xx[:,:25],np.full_like(G[ids],1.65),G[ids]),ids
def prepare(files,N,seed=8901):
 rng=np.random.default_rng(seed);Z=[];J=[]
 for file in files:
  if file.endswith('.npz'):
   data=np.load(file)
   take=data['c'].argsort()[:max(10,N//len(files))]
   Z.extend(data['z'][take]);J.extend(data['I'][take])
  else:
   z,I=load(file)
   a,b=sample((z,I),N//len(files),rng);Z.extend(a);J.extend(b)
 z,I=np.array(Z),np.array(J)
 z=norm_z(z,I)
 return z,I
if __name__=='__main__':
 tag=sys.argv[1];N=int(sys.argv[2])
 z,I=prepare(sys.argv[3:],N)
 print('preparing',len(z),MODE,len(regular))
 z,I=flow(z,I,[(5,.003,.0015,0,90,.5),(4,.012,.003,0,90),(4,.05,.004,0,70),(4,.035,.003,.00016,55),(4,.07,.004,.00065,50),(4,.12,.004,.004,55)],'models/'+tag+'c')
 z,c=optimize(z,I,[(4,.02,70),(4,.12,60),(6,.95,45)])
 record(z,I,c,tag)
