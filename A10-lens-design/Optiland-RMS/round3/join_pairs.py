"""Profile the true common surface. Its curvature is tied after the glass coordinate transform."""
from activepairs import *
from joined import solve,set_gap
def run_join(label,tag,N):
 z,i=load('models/'+label)
 set_gap(.05,.002,True,4.0796)
 # Verify that the 43-parameter and physical glass evaluations match.
 x=pack(z[None],i[None])
 v=optical(cp.asarray(x),cp.zeros(1),7,False,1.,1.,3)[0,0].get()
 r=optical(cp.asarray(z[None]),cp.asarray(G[i][None]),7,False,1.,1.,3)[0,0].get()
 print('parameterizations',abs(v-r).max())
 assert abs(v-r).max()<1e-10
 bank=[];seen=set()
 for n,opt in enumerate([(2e-6,.045,.002,1e-5),(2e-5,.1,.03,4e-5),(5.e-6,.005,.008,2.5e-5),(1.e-6,.15,.001,1e-6),(3e-6,.045,.015,5e-6)]):
  Z,J=pairset(z,i,N,opt,567+n)
  for zz,j in zip(Z,J):
   if tuple(j) not in seen:bank.append((zz,j));seen.add(tuple(j))
 Z,J=map(np.stack,zip(*bank))
 solve(Z,J,tag,.05,.002,4.0796)
if __name__=='__main__':run_join(sys.argv[1],sys.argv[2],int(sys.argv[3]))
