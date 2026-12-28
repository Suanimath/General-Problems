"""Nonlinear material responses after each individual real-ray partial reoptimization."""
from sweep3 import *
def responses(src,tag):
 Z,J=proposals(src)
 z,i=load("models/"+src)
 F=[];U=[]
 for a in range(0,len(J),448):
  s=slice(a,a+448)
  u=tune(Z[s],J[s],[(4,.01,28,2),(6,.09,32,2),(6,.55,26,3)])
  f=optical(cp.asarray(u),cp.asarray(G[J[s]]),6,False,1.,1.,4)[:,0]
  c=cp.sqrt(merit(f,.6)).get()*1000
  U.append(u);F.append(f.get())
  if a%1792==0:print(a,np.round(np.quantile(c,[0,.1,.5]),6))
 U=np.vstack(U);F=np.vstack(F)
 # Use one base that was itself optimized with exactly the same schedule.
 orig=np.nonzero((J==i).all(axis=1))[0]
 b=orig[0] if len(orig) else np.linalg.norm(F[:,:-41],axis=1).argmin()
 y0=optical(cp.asarray(U[b:b+1]),cp.asarray(G[J[b:b+1]]),6,True,1.,1.,4)[0].get()
 assert np.max(abs(F[b]-y0[0]))<2.e-10
 print('base',b,'captured',len(orig),'RMS um',np.linalg.norm(F[b,:-41])*1.e3)
 np.savez("models/"+tag+".npz",base=b,F=F.astype(np.float32),z=U,I=J,anchor=y0)
if __name__=="__main__":responses(*sys.argv[1:3])

