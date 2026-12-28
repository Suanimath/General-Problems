"""Three-colour power-preserving initialization of the first three lenses."""
from sweep3 import *
def frontseed(label):
 z,i=load("models/"+label)
 a=unique()
 q=np.load('models/scan_ranks.npz')
 order=q["c"].reshape(6,-1).argsort(axis=1)
 # Unusual partial dispersion anchors, independently of the third glass.
 A=a[order[0,:5]];B=a[order[1,:5]]
 print('anchors',[names[l]for l in A],[names[l]for l in B])
 new=np.array(list(product(A,B,a)),dtype=int)
 J=np.tile(i,(len(new),1));J[:,:3]=new
 # F,d,C powers p = (Nd-1)(c1-c2), units cm^-1 times 10.
 def Q(g):
  f,d,c=np.moveaxis(g,-1,0)
  return np.stack((np.ones_like(d),50.*(f-c)/(d-1),1350.*(.3*f-d+.7*c)/(d-1)),axis=-2)
 ps=(G[i[:3],1]-1.)*(z[:6:2]-z[1:6:2])
 m=Q(G[i[:3]])@ps
 Qn=Q(G[new]);valid=np.abs(np.linalg.det(Qn))>1.e-6
 J=J[valid];Qn=Qn[valid]
 target=np.tile(m,(len(J),1))
 p=np.linalg.solve(Qn,target[:,:,None])[:,:,0]
 delta=np.max(abs(p-ps),axis=1)
 keep=(delta<3.5)&(abs(p[:,1])>1.)&(abs(p[:,2])>1.)
 J=J[keep];p=p[keep];Qn=Qn[keep]
 e=np.max(abs((Qn@p[:,:,None])[:,:,0]-m))
 assert e<1e-9
 Z=transport(np.tile(z,(len(J),1)),G[i],G[J])
 ang=(p-ps)/(2.*(G[J[:,:3],1]-1.))
 Z[:,:6:2]+=ang;Z[:,1:6:2]-=ang
 print('viable',len(J),'of',len(new),'thin-moment max error',e)
 return Z,J
def run(label,tag,cap=8500):
 Z,J=frontseed(label)
 z,i=load("models/"+label)
 # Select via actual initial meridional and skew rays. Also preserve diversity.
 full=[]
 for k in range(0,len(J),512):
  pace(cp)
  s=slice(k,k+512)
  f=optical(cp.asarray(Z[s]),cp.asarray(G[J[s]]),4,False,1.,1.,3)[:,0]
  full.append(cp.sqrt(merit(f,.02)).get()*1000)
 cost=np.concatenate(full)
 _,idx=np.unique(J[:,:2],axis=0,return_inverse=True)
 ok0=np.where(cost<10000)[0];rng=np.random.default_rng(417)
 sel=[]
 for j in range(idx.max()+1):
  entries=ok0[idx[ok0]==j]
  if not len(entries):continue
  pick=entries[np.argsort(cost[entries])]
  print('pair',j,len(pick),'best initial um',cost[pick[0]])
  sel.extend(pick[:200])
  sel.extend(rng.choice(pick,min(150,len(pick)),replace=False))
 sel=np.unique(np.r_[np.asarray(sel,int),np.argsort(cost)[:min(cap//2,len(ok0))]])
 if len(sel)>cap:sel=sel[np.argsort(cost[sel])[:cap]]
 print('tracing',len(sel))
 np.savez('models/'+tag+'_raw.npz',I=J[sel],z=Z[sel],c=cost[sel])
 sweep(Z[sel],J[sel],tag,1090)
if __name__=='__main__':run(*sys.argv[1:3])

