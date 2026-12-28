"""Exact pair catalogue rankings in each local profiled common-cap model."""
from branch_response import *
from itertools import combinations
from scipy.spatial import cKDTree
def build(tag,dst,n):
 assert dst.startswith('branch_')
 good=np.array([k for k in ok if names[k] in bulk])
 alpha=np.array([bulk.get(name,[10.,10.,10.]) for name in names])
 ref=json.load(open('models/'+tag+'.json'));d0=np.array(ref['physical'])[16:32:2]
 print('catalog size',len(good))
 rows=[];keys=set();origin=[]
 for l,lam in enumerate([.00025,.000065,.0007]):
  R,T,x,I,j=project(tag,lam);k=2*j+1
  W=(coords[good][None]-coords[I][:,None])@R[:,:24].reshape(25,8,3).transpose(1,2,0)
  U=np.sum(W**2,axis=2);r=R[:,-1]
  ab=(alpha[good,0][None]-alpha[I,0][:,None])*d0[:,None]
  ab0=d0@alpha[I,0]
  best=np.inf
  for a,b in combinations(range(8),2):
   cost=(2.*(W[a]+r))@W[b].T
   cost+=np.sum((W[a]+r)**2,axis=1)[:,None]
   cost+=U[b][None]
   # Only ordinary catalog materials. Reserve at least exp(-.18)
   # of the incident blue power in the axial Beer-Lambert estimate.
   cost[(ab[a,:,None]+ab[b,None,:]+ab0)>.18]=np.inf
   cost[I[a]==good]=np.inf;cost[:,I[b]==good]=np.inf
   p=np.argpartition(cost.ravel(),n*4)[:n*4]
   ix=p[np.argsort(cost.ravel()[p])];best=min(best,cost.ravel()[ix[0]])
   count=0
   for flat in ix:
    u,v=divmod(int(flat),len(good))
    key=I.copy();key[[a,b]]=good[[u,v]]
    if abs(G[key[j],1]-G[key[j+1],1])<.08 or tuple(key) in keys:continue
    if not np.isfinite(cost[u,v]):continue
    delta=np.r_[(coords[key]-coords[I]).ravel(),1.]
    step=T@delta
    blend=min(1.,1.4/max(.001,np.max(abs(step))))
    z=transfer(x[:33]+blend*step,np.full((8,3),1.65),G[key])
    z[k+1]=z[k];z[k+16]=0.
    if abs(z[k])>13.:continue
    rows.append((z,key,np.array([a,b,lam,cost[u,v],blend,ab[a,u]+ab[b,v]+ab0])))
    keys.add(tuple(key));count+=1
    if count>=n:break
  print('lambda',lam,'baseline',r@r,'best projected',best,'total',len(rows))
 z,i,m=map(np.stack,zip(*rows));idx=np.argsort(m[:,3])
 np.savez('models/'+dst+'.npz',z=z[idx],I=i[idx],meta=m[idx],slot=ref['slot'],efl=ref['efl'],fno=ref['fno'],contact=j)
 for k in idx[:3]:print('lead',m[k],[names[h]for h in i[k]])
if __name__=='__main__':build(sys.argv[1],sys.argv[2],int(sys.argv[3]))
