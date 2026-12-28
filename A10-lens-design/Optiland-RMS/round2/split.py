"""Relax a shared interface into two refracting surfaces at constant paraxial power."""
from lattice import *
def generate(tag):
 files=['jc.npz','joined.npz','space5.npz','space15.npz','space50.npz','front.npz','apr.npz','tq11.npz','recall10.npz','a3f.npz']
 z,i=shortlist(files,2100)
 Z=[];I=[]
 for d,da in [(0.,0.),(.00025,.00015),(.0017,.00014),(.004,.0008)]:
  x=z.copy()
  valid=(abs(x[:,7]-x[:,8])<.1)&(x[:,19]<.1)
  if d>0:
   u,v=G[i[:,3],1],G[i[:,4],1]
   c=((1-u)*x[:,7]+(v-1)*x[:,8])/(v-u+1e-20)
   c1=c-(v-1)*da/(v-u+1e-20)
   x[:,7]=c1
   x[:,8]=c1+da
   x[:,19]=d
   x=x[valid];I.append(i[valid])
  else:I.append(i)
  Z.append(x)
 solve_designs(np.vstack(Z),np.vstack(I),tag,1280)
if __name__=='__main__':generate(sys.argv[1])
