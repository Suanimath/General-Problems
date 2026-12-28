"""Coordinate exchange about an existing lens, with a fresh nonlinear solve for each entry."""
from lattice import *
def unique():
 return ok[np.unique(G[ok].round(10),axis=0,return_index=True)[1]]
def proposals(src):
 z,i=load('models/'+src);a=unique()
 print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],cp.ones(1,dtype=cp.float64).dtype,'usable',len(ok),'spectra',len(a),'seed',src)
 j=np.tile(i,(6,len(a),1))
 for l in range(6):j[l,:,l]=a
 j=j.reshape(-1,6)
 t=transport(np.tile(z,(len(j),1)),G[i],G[j])
 return t,j
def sweep(Z,J,tag,top=1344):
 print('designs',len(Z))
 first=[]
 for a in range(0,len(J),512):
  ix=slice(a,a+512);i=J[ix]
  u=tune(Z[ix],i,[(4,.01,26,2),(6,.086,27,2)])
  f=optical(cp.asarray(u),cp.asarray(G[i]),7,False,1.,1.,3)[:,0]
  c=cp.sqrt(merit(f,.1)).get()*1000
  first.append((u,c))
  if a%2048==0:print('coarse',a,np.round(np.nanquantile(c,[0,.1,.5]),7))
 U,C=map(np.concatenate,zip(*first))
 idx=np.argsort(C)[:top];z=U[idx];i=J[idx]
 for a in range(0,len(i),448):
  ix=slice(a,a+448)
  z[ix]=tune(z[ix],i[ix],[(6,.24,44,3),(7,.95,60,3)])
 f=optical(cp.asarray(z),cp.asarray(G[i]),7,False,1.,1.,3)[:,0]
 c=cp.sqrt(merit(f,1.)).get()*1000
 keep=c.argsort()[:160]
 np.savez('models/'+tag+'_ranks.npz',I=J,c=C,short=idx,final=c)
 stats(z[keep],i[keep],tag)
if __name__=='__main__':sweep(*proposals(sys.argv[1]),sys.argv[2])
