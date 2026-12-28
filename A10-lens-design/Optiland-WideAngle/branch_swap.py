"""Profile a discrete two-glass exchange inside a fixed stop topology.

The KKT linearization preserves the active clearances.  Eliminate the
geometry using an orthonormal nullspace, project onto remaining catalog
coordinates, and evaluate every unordered pair of glass positions.
"""
from branch_refine import *
from itertools import combinations
from scipy.linalg import null_space
def projected(seed):
 z,I=load(seed);cfg=json.loads(Path('models/'+seed+'.json').read_text())
 job=Task(I,cfg['slot'],gap=.05,margin=.003);job.stop_clearance=.02
 job.full_stop=False;job.dlimit=.019935;job.hold_nominal=True
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 x=np.r_[transfer(z,G[I],np.full((8,3),1.65)),cfg['efl'],cfg['fno'],coords[I].ravel()]
 r,g,M=job.evaluate(x,7,8)
 ix=g.v<1.e-6
 A=r.j[:,:33]/np.sqrt(8.);B=np.column_stack([r.j[:,35:],r.v])/np.sqrt(8.)
 H=g.j[ix,:33];F=np.column_stack([g.j[ix,35:],g.v[ix]])
 y=np.linalg.norm(H,axis=1);H/=y[:,None];F/=y[:,None]
 fixed=[np.argmax(abs(x[:16]))]+([31] if job.slot>=8 else [])
 H=np.vstack([H,np.eye(33)[fixed]]);F=np.vstack([F,np.zeros((len(fixed),25))])
 N=null_space(H);solution=np.linalg.lstsq(H,-F,rcond=None)[0]
 print(seed,'score',polish.loss(r),'active',len(H),'null',N.shape[1],'slack',g.v.min())
 assert np.max(abs(H@solution+F))<1.e-8
 def fit(lam):
  U=np.vstack([A,np.diag(np.r_[np.ones(16),np.full(16,.235),1.])*lam])
  V=np.vstack([B,np.zeros((33,25))])
  step=solution-N@np.linalg.lstsq(U@N,U@solution+V,rcond=None)[0]
  R=np.linalg.qr(np.vstack([U@step+V,np.diag([lam*.20]*24+[0.])]),mode='r')
  return R,step
 return cfg,I,x,fit

def propose(seed,dst,n):
 assert dst.startswith('branch_')
 cfg,I,x,fit=projected(seed)
 sel=np.array([k for k in ok if names[k] in bulk])
 alpha=np.array([bulk.get(name,[100.,100.,100.]) for name in names])
 d0=np.array(cfg['physical'])[16:32:2]
 base=d0@alpha[I,0]
 delta=(alpha[sel,0][None,:]-alpha[I,0][:,None])*d0[:,None]
 kept=set();rows=[];stats=[]
 for v in [.000065,.0002,.00055]:
  R,T=fit(v);r=R[:,-1]
  W=(coords[sel][None]-coords[I][:,None])@R[:,:24].reshape(25,8,3).transpose(1,2,0)
  V=np.sum(W**2,axis=-1)
  best=1.;count=0
  for a,b in combinations(range(8),2):
   cost=(2.*(W[a]+r))@W[b].T
   cost+=np.sum((W[a]+r)**2,axis=1)[:,None]
   cost+=V[b][None,:]
   cost[(delta[a,:,None]+delta[b,None,:]+base)>.175]=np.inf
   cost[sel==I[a]]=np.inf;cost[:,sel==I[b]]=np.inf
   p=np.argpartition(cost.ravel(),6*n)[:6*n];ids=p[np.argsort(cost.ravel()[p])]
   if not np.isfinite(cost.ravel()[ids[0]]):continue
   count_here=0;best=min(best,cost.ravel()[ids[0]])
   for m in ids:
    u,w=divmod(int(m),len(sel));new=I.copy();new[[a,b]]=sel[[u,w]]
    if tuple(new) in kept or not np.isfinite(cost[u,w]):continue
    step=T@np.r_[(coords[new]-coords[I]).ravel(),1.]
    weight=min(1.,1.45/max(.001,max(abs(step))))
    y=transfer(x[:33]+weight*step,np.full((8,3),1.65),G[new])
    rows.append((y,new,np.array([a,b,cost[u,w],v,weight])))
    kept.add(tuple(new));count+=1;count_here+=1
    if count_here>=n:break
  stats.append(dict(weight=v,reference=r@r,best=best,count=count))
  print('local',stats[-1],flush=True)
 z,i,m=map(np.stack,zip(*rows));j=np.argsort(m[:,2])
 np.savez('models/'+dst+'.npz',z=z[j],I=i[j],meta=m[j],slot=cfg['slot'],efl=cfg['efl'],fno=cfg['fno'])
 Path('runs/'+dst+'_profile.json').write_text(json.dumps(dict(seed=seed,slot=cfg['slot'],catalog=len(sel),n=len(j),profiles=stats),indent=2)+'\n')
if __name__=='__main__':
 for t in sys.argv[1:]:
  a,b,n=t.split(',');propose(a,b,int(n))
