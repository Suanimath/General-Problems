"""Conditioned perturbations of a high-quality architecture. Preserve d-line power."""
from conditional import *
from island import repair
def local(labels,tag,seed,N):
 rng=np.random.default_rng(seed)
 bank=[]
 for f in labels:
  z,i=load(f)
  zz,I=sample((z,i),N,rng)
  zz[:N//3]=z;I[:N//3]=i
  bank.append((zz,I))
 z,I=repair(*map(np.vstack,zip(*bank)))
 z=norm_z(z,I);B=len(z)
 # Partially restrict catalog anchors; other dimensions span the continuous optical hull.
 fix=np.isin(I,rare)|(rng.random(I.shape)<rng.choice([0.,.16,.3,.5,.66],(B,1)))
 fix[::9]=np.isin(I[::9],rare)
 x=pack(z,I)
 h0=x[:,25:].copy()
 x[:,25:]+=rng.normal(size=h0.shape)*np.repeat(~fix,3,axis=1)*rng.choice([0.,.015,.07,.15],(B,1))
 x[::N,25:]=h0[::N]
 x,c=optimize_gpu(x,None,[(4,.006,84,.85,2,.001,0),(4,.025,99,1.,2,.003,0),(6,.12,75,1.,3,.004,0)],fix=fix,verbose=True)
 spot,pen=evaluate(x,None,13)
 cost=np.hypot(spot,.12*pen)
 print('dense',np.round(np.nanquantile(cost,[0,.01,.1,.5]),6))
 np.savez('models/'+tag+'.npz',x=x,c=cost,relaxed_um=spot,penalty_um=pen,fixed=fix,z=z,I=I)
 z,I=project(x,fix.copy(),seed+929,.000095)
 keep(z,I,tag+'f')
if __name__=='__main__':local(sys.argv[3:],sys.argv[1],735+MODE+int(os.getenv("TRIAL","0")),int(sys.argv[2]))
