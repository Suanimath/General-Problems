"""Preserve surface powers and reduced thicknesses, then optimize non-paraxial residuals."""
from basin import *
def transport(z,g0,g1):
 out=np.copy(z)
 old=g0[...,1];new=g1[...,1]
 out[...,:12]*=np.repeat((old-1)/(new-1),2,axis=-1)
 out[...,12:23:2]*=new/old
 return out
def coords(g):
 f,d,c=np.moveaxis(g,-1,0)
 return np.stack((1/d,(f-c)/(d-1),(.3*f-d+.7*c)/(d-1)),axis=-1)*[20.,50.,1350.]
h=coords(G)
nbr=ok[cKDTree(h[ok]).query(h,k=256)[1]]
def sample(ref,n,rng):
 z,i=ref;I=np.tile(i,(n,1))
 for j in range(1,n):
  for t in range(rng.integers(1,5)):
   k=rng.choice([0,1,2,4,5,3] if j%4==0 else [0,1,2,4,5])
   I[j,k]=nbr[i[k],int(rng.random()**2*255)+1]
  if j%13==0:I[j,3]=rng.choice([names.index(t)for t in ['NSG:Pilkington-Optiwhite','MISC:Vogt-5ppm','MISC:Rubin-clear']])
 zz=transport(np.tile(z,(n,1)),G[i],G[I])
 return zz,I
def fit_stops(tag,n):
 rng=np.random.default_rng(8024)
 z,I=map(np.vstack,zip(*(sample(load(l),n,rng)for l in ['best','L11','m308','endproj320'])))
 z,c=optimize(z,I,[(4,.009,45,.3),(4,.035,55,.7),(4,.1,60),(6,.9,45)])
 print('mode',MODE,'n',len(c),'quantiles',np.nanquantile(c,[0,.1,.5]))
 record(z,I,c,tag)
if __name__=='__main__':fit_stops(sys.argv[1],int(sys.argv[2]))
