"""Sequential catalog projection using the profiled local optical metric."""
from fast import *
def descend(x,fix,order,step,rng,short=False,eps=.00012):
 B=len(x)
 t=cp.asarray(np.ascontiguousarray(x))
 flag=cp.asarray(fix)
 yy=optical(t,cp.zeros(1),4,True,.035,1.,3)
 J=yy[:,1:]
 J[:,25:]*=~flag.repeat(3,axis=1)[:,:,None]
 rhs=J@yy[:,:1].transpose(0,2,1)
 # Hessian metric and conditional optical covariance. Surface powers, reduced
 # thicknesses, and material all move in each solve. Fixed materials stay fixed.
 scale=cp.asarray(rng.choice([.24,.5,1.,2.5],B)*eps)
 W=cp.asarray([.07]*12+[.019]*11+[.04,.1]+[1.]*18)
 H=J@J.transpose(0,2,1)+cp.diag(W**2)*(scale**2)[:,None,None]
 # Include active convex boundaries for the still-continuous elements.
 normal=cp.asarray(ConvexHull(h[regular]).equations)
 mask=(t[:,25:].reshape(B*6,3)@normal[:,:3].T+normal[:,3]>-.0002)&(~flag.reshape(-1,1))
 ix=cp.arange(25,43).reshape(6,3)
 dh=mask.astype(cp.float64)@(normal[:,:3,None]*normal[:,None,:3]).reshape(-1,9)
 H[:,ix[:,:,None],ix[:,None,:]]+=dh.reshape(-1,6,3,3)*1.e-7
 # lens indicated by random elimination order
 which=order[:,step]
 jj=cp.asarray(25+3*which[:,None]+np.arange(3))
 ar=cp.arange(B)[:,None]
 demand=cp.zeros((B,43,4));demand[:,:,0]=-rhs[:,:,0]
 demand[ar,jj,1+cp.arange(3)]=1.
 sol=cp.linalg.solve(H,demand);u=sol[:,:,0]
 R=sol[ar,jj,1:]
 L=cp.linalg.inv(R)
 pref=t[ar,jj]+u[ar,jj]
 delta=cp.asarray(h[ok])[None,:,:]-pref[:,None,:]
 score=cp.sum((delta@L)*delta,axis=2)
 temp=cp.asarray((eps*rng.choice([.025,.08,.16,.28,.5,1.],B))**2)
 temp[::8]=0.
 noise=-cp.log(-cp.log(cp.asarray(rng.uniform(.000001,.999999,(B,len(ok))))))
 pick=cp.argmin(score-temp[:,None]*noise,axis=1)
 target=cp.asarray(h[ok])[pick]
 correction=sol[:,:,1:]@(L@(target-pref)[:,:,None])
 dx=u+correction[:,:,0]
 # Trust-region cap. The selected catalog triplet remains exact.
 cap=cp.max(cp.abs(dx)*cp.asarray([1.]*12+[.4]*12+[1.]+[1.5]*18),axis=1)
 alpha=cp.minimum(.85,.85/(1e-9+cap))
 alpha[::7]=0.
 t=t+dx*alpha[:,None]
 t[ar,jj]=target
 new=t.get();new[fix[np.arange(B),which]]=x[fix[np.arange(B),which]]
 fix[np.arange(B),which]=True
 return new
def project(x,fix,seed,eps=.00012):
 rng=np.random.default_rng(seed);B=len(x)
 order=np.argsort(rng.random((B,6))+fix*2,axis=1)
 for s in range(6):
  if np.all(fix):break
  x=descend(x,fix,order,s,rng,eps=eps)
  if not np.all(fix):
   x,c=optimize_gpu(x,None,[(4,.022,35,1.,2,.003,0),(4,.075,17,1.,2,.004,0)],fix=fix)
   print('fixed',s+1,np.round(np.nanquantile(c,[0,.1,.5]),6))
 z,I=snap(x)
 return optimize_gpu(z,I,[(4,.03,62,1.,2),(6,.12,55,1.,3),(6,1.,38,1.,3)])[0],I
def run(files,N,tag):
 cases=[];locked=[]
 for fn in files:
  q=np.load('models/'+fn+'.npz')
  jj=q['c'].argsort()[:10]
  mult=np.floor((np.arange(N)/N)**2.4*len(jj)).astype(int)
  cases.append(q['x'][jj[mult]]);locked.append(q['fixed'][jj[mult]])
 x=np.vstack(cases);fix=np.vstack(locked)
 print('start',MODE,len(x))
 z,I=project(x,fix,seed=63243+MODE)
 c=keep(z,I,tag);print('projected',np.nanmin(c.reshape(len(files),-1),axis=1))
if __name__=='__main__':run(sys.argv[3:],int(sys.argv[2]),sys.argv[1])
