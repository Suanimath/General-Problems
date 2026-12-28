"""Rank catalog replacements with a signed, physically constrained second variation."""
from branch_refine import *
from itertools import combinations
def catalog(key,dst,L):
 assert key.startswith('branch_') and dst.startswith('branch_')
 data=np.load('models/'+key+'_local.npz');x=data['x'];I=data['I'];slot=int(data['slot'])
 cfg=json.loads(Path('models/'+key+'.json').read_text())
 idx=np.array([j for j in ok if names[j] in bulk])
 alpha=np.array([bulk.get(name,[100.,100.,100.])for name in names])
 U=coords[idx][None]-coords[I][:,None,:]
 B=np.asarray(cfg['physical'])[16:32:2];d=(alpha[idx,0][None]-alpha[I,0][:,None])*B[:,None];base=B@alpha[I,0]
 W=np.r_[[1.]*16,[.30]*15,[.85,.38]]
 seen=set();rows=[]
 for c,(penalty,trust,limit) in enumerate([(2.2e-6,.47,.65),(3.8e-7,.83,.94),(1.3e-7,1.68,1.72)]):
  H=data['mat'];T=data['step'];g=data['slope']
  R=H+2.*penalty*((W[:,None]*T).T@(W[:,None]*T)+.50*np.eye(24))
  min_margin=data['margin']<.0015
  R+=.0025*(data['margin_grad'][min_margin].T@data['margin_grad'][min_margin])
  q=[slice(3*j,3*j+3)for j in range(8)]
  unary=np.stack([U[j]@g[t]+.5*np.sum((U[j]@R[t,t])*U[j],axis=1)for j,t in enumerate(q)])
  dist=np.linalg.norm(U,axis=2)
  unary[dist>limit]=np.inf;unary[dist<1.e-8]=np.inf
  count=0
  for a,b in combinations(range(8),2):
   u=np.flatnonzero(np.isfinite(unary[a]));v=np.flatnonzero(np.isfinite(unary[b]))
   if not len(u) or not len(v):continue
   cost=(U[a,u]@R[q[a],q[b]])@U[b,v].T
   cost+=unary[a,u,None]+unary[b,v][None,:]
   cost[base+d[a,u,None]+d[b,v][None,:]>.18]=np.inf
   nn=min(cost.size,L*120)
   ids=np.argpartition(cost.ravel(),nn-1)[:nn];ids=ids[np.argsort(cost.ravel()[ids])]
   cand=np.tile(I,(len(ids),1));cand[:,a]=idx[u[ids//len(v)]];cand[:,b]=idx[v[ids%len(v)]]
   delta=(coords[cand]-coords[I]).reshape(-1,24);step=delta@T.T
   # A finite geometry displacement, clearance reserve, and actual
   # power-preserving glass substitution all matter for recovery.
   risk=np.max(abs(step)*W,axis=1)
   active=np.flatnonzero(data['margin']<.20)
   slack=data['margin'][active]+delta@data['margin_grad'][active].T
   admitted=(risk<trust)&(slack.min(axis=1)>-.002)&np.isfinite(cost.ravel()[ids])
   accepted=0
   for j in np.flatnonzero(admitted):
    glass=cand[j]
    if tuple(glass) in seen:continue
    seen.add(tuple(glass))
    z=transfer(x[:33]+step[j],np.full((8,3),1.65),G[glass])
    dF=g@delta[j]+.5*delta[j]@H@delta[j]
    curv=delta[j]@H@delta[j]
    rows.append((z,glass,np.array([a,b,dF,c,risk[j],curv,cost.ravel()[ids[j]],slack[j].min()])))
    count+=1;accepted+=1
    if accepted>=L:break
  print(key,'trust',trust,'count',count,flush=True)
 z,i,m=map(np.stack,zip(*rows));index=np.argsort(m[:,6])
 np.savez('models/'+dst+'.npz',z=z[index],I=i[index],meta=m[index],slot=slot,efl=cfg['efl'],fno=cfg['fno'])
 chosen=[]
 for l in index:
  group=tuple(m[l,:2])
  if group in chosen:continue
  name=dst+'_pick'+str(len(chosen));chosen.append(group)
  save(name,z[l],i[l],slot,cfg['efl'],cfg['fno'],metadata=m[l].tolist())
  a,b=map(int,group)
  print(name,names[i[l,a]],names[i[l,b]],m[l],flush=True)
  if len(chosen)==5:break
 Path('runs/'+dst+'_stats.json').write_text(json.dumps(dict(source=key,slot=slot,top_count=len(z),
       negative_curvature=int(np.sum(m[:,5]<0)),predicted_gain=int(np.sum(m[:,2]<0)),best=m[index[0]].tolist()),indent=2)+'\n')
if __name__=='__main__':
 for arg in sys.argv[1:]:
  a,b,c=arg.split(',');catalog(a,b,int(c))
