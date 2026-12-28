"""Re-evaluate shortlist candidates after moving the physical aperture to a tangent plane."""
from first import *
from endpoint_seeds import memory
def test():
 for slot in [10,11,15,16]:
  z,i,_=load('plane')if slot<15 else fixture()
  u=grids(cp.array(z[None]),cp.array(G[i][None]),cp.array([slot],dtype=cp.int32),2,.001)[0,0].get()
  w=evalcpu(z,i,slot,2,.001)[0]
  print('check endpoints',slot,np.max(abs(w-u)));assert np.max(abs(w-u))<5.e-10
if __name__=='__main__':
 test()
 with np.load('models/endpoint_seeds.npz') as src:z,i,s=(src[v] for v in ('z','i','s'))
 memory('start')
 print('endpoint trials',len(z))
 h=[]
 for a in range(0,len(z),1024):
  memory(a)
  q=slice(a,a+1024)
  h.append(optimize(z[q],i[q],s[q],[(8,.08,27),(1,.45,25),(2,2.,17)],eps=.00001,ret=True,verbose=True))
 z,c=map(np.concatenate,zip(*h));order=np.argsort(c)
 j=np.unique(np.concatenate([order[:192]]+[order[s[order]==mode][:36] for mode in np.unique(s)]))
 i=i[j];s=s[j]
 z,c=optimize(z[j],i,s,[(3,6.,25)],eps=.000001,ret=True,verbose=True)
 for mode in np.unique(s):
  ix=np.where(s==mode)[0];j=ix[c[ix].argmin()]
  print('best in slot',mode,c[j],*(names[t]for t in i[j]))
 memory('done')
 show(z,i,s,c,'tangent',keep=len(z),eps=.000001)
