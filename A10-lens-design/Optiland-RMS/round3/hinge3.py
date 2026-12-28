"""Replace any interior two-surface block while preserving its d-line transfer matrix.
The same formula can invert a thick lens, reshape an air gap or redistribute power.
Lengths are reduced by the actual propagation index. Vertex order remains fixed.
"""
from solve import *
def matrix(z,i):
 A,B,C,D=1.,0.,0.,1.
 for j in range(12):
  n=G[i[:,j//2],1];p=z[:,j]*.01*(n-1)*(-1)**j
  C=C-p*A;D=D-p*B
  if j<11:
   t=z[:,12+j]/(1 if j%2 else n)
   A=A+C*t;B=B+D*t
 return np.stack([A,B,C,D],axis=1)
def move(Z,I,k,rng,flip=False):
 x=Z.copy()
 left,mid,right=(G[I[:,j//2],1] if j%2==0 else np.ones(len(x)) for j in [k-1,k,k+1])
 nl=mid-left;nr=right-mid
 l=Z[:,k+11]/left;t=Z[:,k+12]/mid;r=Z[:,k+13]/right
 P=Z[:,k]*nl*.01;Q=Z[:,k+1]*nr*.01
 F=P+Q-t*P*Q
 if flip:
  u=t.copy();V=P.copy();U=Q.copy()
 else:
  # Broad changes of thickness and bending, including a split of near contacts.
  u=np.maximum(.0003,np.minimum(36.,t*np.exp(rng.normal(0.,.68,len(t)))+rng.normal(0.,.6,len(t))))
  u=np.maximum(u,2.10/mid if k%2==0 else .0003)
  V=Q+rng.normal(0.,1.,len(t))*np.minimum(.045,.012+.55*abs(Q))
  U=(F-V)/(1.-u*V)
 l2=l+(t*Q-u*V)/F
 r2=r+(t*P-u*U)/F
 x[:,k]=100*U/nl;x[:,k+1]=100*V/nr
 x[:,k+11]=l2*left;x[:,k+12]=u*mid;x[:,k+13]=r2*right
 # Reject nonpositive spacings and grossly unreal caps. Full Snell constraints follow.
 use=(np.abs(F)>1.e-5)&(l2>0.)&(r2>0.)&(x[:,12:23:2].min(1)>1.64)
 use&=(np.max(np.abs(x[:,:12]),axis=1)<13.)&(np.max(np.abs(x[:,:12]-Z[:,:12]),axis=1)>.75)
 use&=(np.abs(x[:,12:23].sum(1)-Z[:,12:23].sum(1))<9.)
 return x[use],I[use].copy(),use
def assemble(N,seed):
 sources=['qt','scan','markov','combine','treeB','shellair']
 bank=[]
 for key in sources:
  q=np.load('models/'+key+'.npz')
  bank.extend([(q['z'][v],q['I'][v])for v in np.argsort(q['c'])[:95]])
 z,i=map(np.stack,zip(*bank))
 rng=np.random.default_rng(seed);keep=[]
 for k in range(1,10):
  sel=rng.integers(0,len(z),N)
  sel[:N//4]=0
  for step in (False,True):
   t=sel if not step else np.arange(len(z))
   u,j,good=move(z[t],i[t],k,rng,step)
   if not len(u):continue
   diff=np.max(abs(matrix(u,j)-matrix(z[t][good],j)))
   print('replacement',k,'swap',step,'count',len(u),'matrix max error',diff)
   assert diff<1.e-9
   keep.append((u,j,np.full(len(u),k+step*10)))
 return tuple(map(np.concatenate,zip(*keep)))
def run(tag,N,seed):
 from sweep3 import sweep,cp,pace,optical,merit
 Z,J,group=assemble(N,seed)
 # Keep diverse finite perturbations, then relax at full aperture.
 allcost=[]
 for b in range(0,len(Z),512):
  s=slice(b,b+512);pace(cp)
  y=optical(cp.asarray(Z[s]),cp.asarray(G[J[s]]),4,False,1.,1.,3)[:,0]
  allcost.append(cp.sqrt(merit(y,.008)).get()*1.e3)
 cost=np.concatenate(allcost)
 picks=[];rng=np.random.default_rng(seed+1)
 for h0 in np.unique(group):
  good=np.flatnonzero((group==h0)&(cost<10000.))
  order=good[np.argsort(cost[good])]
  if len(order)==0:continue
  print('section',h0,'valid',len(order),'best',cost[order[0]])
  picks.extend(order[:264])
  picks.extend(rng.choice(order,size=min(len(order),375),replace=False))
 idx=np.unique(picks)
 print('optimize starts',len(idx))
 np.savez('models/'+tag+'_raw.npz',z=Z[idx],I=J[idx],group=group[idx],initial=cost[idx])
 sweep(Z[idx],J[idx],tag,1024)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

