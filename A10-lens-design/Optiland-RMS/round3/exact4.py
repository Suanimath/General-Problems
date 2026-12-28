"""Four real material variables. Exhaust the sublevel set of a *linearized*
regularized model by pair, triple and full response bounds. Bounds are numerical.
The nonlinear re-optimization and official scoring remain separate.
"""
from block4 import *
from itertools import combinations,permutations
import time
settings=[(1.5e-6,7.e-6,.021),(4.e-6,3.e-5,.050),(9.e-6,1.2e-4,.075)]
def host(x):return x if cp is np else x.get()
def projected(Q,H,valid):
 # Project away every unassigned material column. Relaxing the unknown
 # catalogue vectors to arbitrary R^3 can only make the residual smaller.
 others=np.setdiff1d(np.arange(4),valid)
 free=(3*others[:,None]+np.arange(3)).ravel()
 N=null_space(Q[:,free].T) if len(free) else np.eye(13)
 M=Q.T@N
 R=[H[j]@M[j*3:j*3+3] for j in valid];R[0]+=M[-1]
 return [cp.asarray(u) for u in R]
def feasible(Q,H,cut,maxrows=600000):
 guards={};stats=[];start=time.monotonic();n=len(H[0])
 for a,b in combinations(range(4),2):
  pace(cp)
  u,v=projected(Q,H,[a,b]);d=distances(u,v)
  mask=d<=cut**2+1.e-8;count=int(host(cp.count_nonzero(mask)))
  stats.append((count,a,b))
  guards[a,b]=mask;guards[b,a]=mask.T
 (count,i,j)=min(stats);counts=[k[0] for k in stats]
 # Pick the third position most likely to reject the partial assignment.
 order=sorted([k for k in range(4)if k not in (i,j)],key=lambda k:sum(d for d,a,b in stats if k in (a,b)))
 k,l=order
 log=dict(cut=cut,edges=counts,initial=count,order=[i,j,k,l])
 if count>maxrows:return None,None,log
 p,q=cp.nonzero(guards[i,j])
 X,Y,Z=projected(Q,H,[i,j,k])
 W=projected(Q,H,[i,j,k,l])
 result=[];values=[];n3=0;n4=0
 for j0 in range(0,count,640):
  s=slice(j0,j0+640);pace(cp)
  d=distances(X[p[s]]+Y[q[s]],Z)
  ok=(d<=cut**2+1.e-8)&guards[i,k][p[s]]&guards[j,k][q[s]]
  ix,t=cp.nonzero(ok)
  if not len(ix):continue
  u=p[s][ix];v=q[s][ix];n3+=len(ix)
  if n3>maxrows:return None,None,dict(log,triples=n3)
  for b in range(0,len(ix),768):
   pace(cp);s0=slice(b,b+768)
   d=distances(W[0][u[s0]]+W[1][v[s0]]+W[2][t[s0]],W[3])
   mark=(d<=cut**2+1.e-8)&guards[i,l][u[s0]]&guards[j,l][v[s0]]&guards[k,l][t[s0]]
   r,h=cp.nonzero(mark)
   if len(r):
    n4+=len(r)
    if n4>maxrows:return None,None,dict(log,triples=n3)
    indices=cp.stack([u[s0][r],v[s0][r],t[s0][r],h],axis=1)
    result.append(host(indices));values.append(host(d[r,h]))
 log.update(triples=n3,leaves=n4,wall=time.monotonic()-start)
 if n4==0:return np.empty((0,4),int),np.empty(0),log
 J=np.vstack(result)[:,np.argsort([i,j,k,l])]
 v0=np.concatenate(values)
 # Verify every surviving leaf in the original column order and reject
 # any points in the numerical guard band above the cutoff.
 t=np.column_stack([H[a,J[:,a]]for a in range(4)])
 u=t@Q[:,:12].T+Q[:,-1];s=(u*u).sum(1)
 assert np.max(np.abs(s-v0))<1.e-8
 ix=np.where(s<=cut**2)[0]
 keep=ix[np.argsort(s[ix])]
 return J[keep],np.sqrt(s[keep]),log
def solveone(X,I,label,y,s,u,limit,cap):
 Q,T=profile4(y,*settings[s],list(range(4)))
 H=h[u][None]-X[31:].reshape(4,3)[:,None,:]
 J,c,log=feasible(Q,H,limit,maxrows=cap)
 log.update(anchor=str(label),schedule=int(s),finished=J is not None)
 if J is not None:
  log.update(count=len(J),best=c[0]if len(c)else None)
  D=np.tile(I,(len(J),1));D[:,2:]=u[J]
  if len(D):
   log['first_choice']=[names[k]for k in D[0]]
   log['top_64_glass_ids']=D[:64].tolist()
   log['top_64_cost_um']=c[:64].tolist()
  return D,c,T,log
 return None,None,T,log
def test():
 seed=np.random.default_rng(37712)
 for m in [9,13,17,20]:
  A=seed.normal(size=(13,13));Q=np.linalg.qr(A,mode='r')
  H=seed.normal(size=(4,m,3))
  a=np.indices([m]*4).reshape(4,-1).T
  ns=[H[k]@Q[:,3*k:3*k+3].T for k in range(4)]
  cost=np.linalg.norm(sum(y[j]for y,j in zip(ns,a.T))+Q[:,-1],axis=1)
  rank=cost.argsort();cut=(cost[rank[79]]+cost[rank[80]])/2.
  j,u,_=feasible(Q,H,cut)
  assert np.array_equal(j,a[rank[:80]]) and np.max(abs(cost[rank[:80]]-u))<1.e-11
  print('direct exhaustive check',m,len(cost),len(u),np.max(abs(cost[rank[:80]]-u)))
def run(tag,limit,num,cap):
 test();X,I,labels=anchors(num)
 u=unique();data=[];stats=[];near=set()
 if num==0:X,I,labels=X[:3],I[:3],labels[:3]
 for key in ['scan','qt','meet','combine','shellair','tricolor','block','treeA','treeB']:
  file=Path('models/'+key+'_ranks.npz')
  if file.exists():near.update(map(tuple,np.load(file)['I']))
 gy=optical(cp.asarray(X),cp.zeros(1),7,True,1.,1.,4).get()
 for j,Y in enumerate(gy):
  if np.linalg.norm(Y[0,:-41])>.003:continue
  for s in range(3):
   J,c,T,d=solveone(X[j],I[j],labels[j],Y,s,u,limit,cap)
   print(d['anchor'],s,d.get('count'),d.get('best'),'first',d['initial'],'third',d.get('triples'),'finished',d['finished'])
   stats.append(d)
   if J is None or not len(J):continue
   idx=[]
   for l,row in enumerate(J):
    if tuple(row) in near:continue
    idx.append(l);near.add(tuple(row))
    if len(idx)>=220:break
   if not idx:continue
   J=J[idx];c=c[idx]
   dh=np.column_stack((h[J[:,2:]].reshape(-1,12)-X[j,31:],np.ones(len(J))))
   delta=dh@T.T
   step=np.max(abs(delta)*np.r_[[1.]*12,[.35]*12,[1.]],axis=1)
   size=np.minimum(1.,1.35/np.maximum(step,1.e-12))
   Z=transport(X[j,:25]+delta*size[:,None],np.full_like(G[J],1.65),G[J])
   data.append((Z,J,c))
 Path('runs/'+tag+'_sublevel.json').write_text(json.dumps(stats,indent=2,default=float))
 print('new',sum(len(d[0])for d in data))
 if data:
  z,i,c=map(np.concatenate,zip(*data));sel=c.argsort()[:4500]
  np.savez('models/'+tag+'_raw.npz',z=z[sel],I=i[sel],pred=c[sel])
  sweep(z[sel],i[sel],tag,min(len(sel),1100))
if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))

