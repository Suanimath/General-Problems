"""Find diverse form families with low attainable higher-order aberrations."""
from physical import *
from diversity import diverse
import glob
def examine(x,k=6):
 z,g=unpack(x)
 p,it=grid(k);n=len(p);B=len(z)
 y=cp.empty((B,n*30+46),dtype=cp.float64)
 resid(((B+63)//64,),(64,),(cp.asarray(z),cp.asarray(np.ascontiguousarray(g)),cp.asarray(p),np.int32(n),np.int32(it),y,np.int32(1),np.int32(B),np.float64(1.)))
 return cp.linalg.norm(y[:,:-41],axis=1).get()*1e3,cp.linalg.norm(y[:,-41:],axis=1).get()*1.e3
def assemble(files,N,seed):
 rng=np.random.default_rng(seed)
 zz=[];ii=[]
 for file in files:
  p=np.load(file)
  z,I,c=[p[k]for k in ('z','I','c')]
  starts=diverse(z,I,c,min(N//len(files),len(z)))
  zz.extend(z[starts]);ii.extend(I[starts])
 Z=np.stack(zz);J=np.stack(ii)
 # Use the undisturbed public-catalog designs, plus controlled anomalous partial dispersion interventions.
 A=norm_z(Z,J)
 P=(A[:,::2][:,:6]-A[:,1:12:2])*(G[J,1]-1)
 alt=J.copy()
 for j,row in enumerate(P):
  if not np.isin(J[j],rare).any() and rng.random()<.75:
   loc=rng.choice(np.argsort(row)[:rng.choice([1,2,4,6])])
   alt[j,loc]=names.index(rng.choice(['LZOS:Bassarab','NSG:Pilkington-Optiwhite','MISC:Vogt-5ppm'],p=[.73,.14,.13]))
 X=transport(A,G[J],G[alt])
 for j in range(len(J)):
  if loss(X[j],G[alt[j]],0)>1500:
   X[j]=A[j];alt[j]=J[j]
 return X,alt
def explore(tag,files,N):
 z,I=assemble(files,N,123+MODE)
 print('survey',tag,MODE,len(z))
 label='models/'+tag+'c'
 flow(z,I,[(1,.004,.001,0,88,.85),(4,.009,.0015,0,83),(4,.055,.003,0,78)],label)
 t=np.load(label+'.npz')
 x=t['x'];v,g=examine(x,13)
 score=np.hypot(v,.055*g)
 print('dense normalized',np.nanquantile(score,[0,.01,.05,.5]))
 for j in score.argsort()[:4]:print(j,round(v[j],5),round(g[j],5),np.round(x[j,25::3],3))
 np.savez('models/'+tag+'.npz',z=z,I=I,c=score,relaxed_um=v,penalty_um=g)
if __name__=='__main__':explore(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
