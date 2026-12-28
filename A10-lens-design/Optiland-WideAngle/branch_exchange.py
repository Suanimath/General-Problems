"""Coupled two-glass exchange after profiling shape, dispersion and attenuation.

The signed quadratic model is a proposal score only. Re-trace all
selected replacements with named physical glasses and re-optimize.
"""
from branch_refine import *
from itertools import combinations
from curvature import features,universe,alpha

def nominate(key,dst,n,policy='free'):
 assert key.startswith('branch_') and dst.startswith('branch_')
 d=np.load('models/'+key+'_curvature.npz')
 cfg=json.loads(Path('models/'+key+'.json').read_text());slot=cfg['slot'];assert slot==3
 I=d['I'];x=d['x'];source=np.array(cfg['physical'])
 tint=names.index('MISC:Rubin-grey')
 # Keep the current tint location fixed if present, and exclude other
 # filters from this same-absorption-category comparison.
 valid=universe[np.max(alpha[universe],1)<.016]
 free=np.flatnonzero(I!=tint)
 D=features[valid][None]-features[I][:,None,:]
 angle=np.linalg.norm(D[:,:,:3],axis=2)
 col=np.column_stack((np.arange(24).reshape(8,3),np.arange(24,48).reshape(8,3)))
 thickness=source[16:32:2]
 delta_abs=thickness[:,None]*(alpha[valid,0][None,:]-alpha[I,0][:,None])
 prior=thickness@alpha[I,0]
 targets=[(2,1.,.80),(3,1.6,1.55),(1,1.5,1.5),(0,1.2,1.15)]
 assert policy in ('free','strict')
 if policy=='strict':
  from branch_profile import setup
  os.environ['BRANCH_APEX']='.0006'
  job,nom,point=setup(key)
  assert np.max(abs(point-x))<1.e-10
  _,g,_=job.evaluate(point,4,5)
  targets=[(4,.55,.42),(2,.80,.68),(1,1.1,.85),(3,1.45,1.14),(0,1.1,1.00)]
  near=np.flatnonzero(g.v<.14)
  margin=g.v[near]
 seen=set();rows=[];records=[]
 for rank,(k,max_delta,max_move)in enumerate(targets):
  T=d['T'+str(k)];R=d['R'+str(k)];u=d['u'+str(k)]
  penalty=.6e-6 if policy=='free' else [4.4e-6,2.4e-6,1.4e-6,.95e-6,.65e-6][rank]
  W=T*np.r_[[1.]*16,[.28]*15,[.65,.40]][:,None]
  R=R+penalty*(W.T@W+.095*np.eye(48))
  if policy=='strict':
   tangent=g.j[near,:33]@T+g.j[near,35:]
   cap=tangent[(margin>4.e-7)&(margin<.002)]
   R+=.0006*(cap.T@cap)
  self_cost=np.stack([D[j]@u[t]+.5*np.sum((D[j]@R[np.ix_(t,t)])*D[j],axis=1) for j,t in enumerate(col)])
  self_cost[angle>max_delta]=np.inf
  self_cost[(angle<1.e-6)&(np.max(abs(D[:,:,3:]),axis=2)<1.e-7)]=np.inf
  count=0
  for a,b in combinations(free,2):
   ii=np.flatnonzero(np.isfinite(self_cost[a]));jj=np.flatnonzero(np.isfinite(self_cost[b]))
   if not len(ii) or not len(jj):continue
   v=(D[a,ii]@R[np.ix_(col[a],col[b])])@D[b,jj].T
   v+=self_cost[a,ii][:,None]+self_cost[b,jj][None]
   if tint not in I:v[prior+delta_abs[a,ii,None]+delta_abs[b,jj][None,:]>.18]=np.inf
   nd=min(n*200,len(ii)*len(jj))
   ix=np.argpartition(v.ravel(),nd-1)[:nd];ix=ix[np.argsort(v.ravel()[ix])]
   ids=np.tile(I,(len(ix),1));ids[:,a]=valid[ii[ix//len(jj)]];ids[:,b]=valid[jj[ix%len(jj)]]
   diff=(features[ids]-features[I]);delta=np.column_stack((diff[:,:,:3].reshape(-1,24),diff[:,:,3:].reshape(-1,24)))
   step=delta@T.T;motion=np.max(abs(delta@W.T),axis=1)
   allowed=(motion<max_move)&np.isfinite(v.ravel()[ix])
   best=np.flatnonzero(allowed)
   if policy=='strict' and len(best):
    slack=margin+delta[best]@tangent.T
    best=best[np.min(slack,axis=1)>-.0015]
   if not len(best):continue
   # Allocate a subset specifically to improved predicted blue throughput.
   if tint not in I:
    blue=(alpha[ids,0]@thickness)
    clear=best[blue[best]<.094]
    if len(clear):best=np.r_[best[:(n+1)//2],clear[:n],best[(n+1)//2:]]
   taken=0
   for j in best:
    if tuple(ids[j]) in seen:continue
    z=transfer(x[:33]+step[j],np.full((8,3),1.65),G[ids[j]])
    paper=u@delta[j]+.5*delta[j]@d['R'+str(k)]@delta[j]
    rows.append((z,ids[j],np.array([a,b,paper,k,motion[j],v.ravel()[ix[j]],thickness@alpha[ids[j],0]])))
    seen.add(tuple(ids[j]));taken+=1;count+=1
    if taken>=n:break
  records.append(dict(profile=k,n=count,displacement=max_move))
 z,i,m=map(np.stack,zip(*rows));order=np.argsort(m[:,5])
 meta=dict(source=key,slot=slot,policy=policy,tint=bool(tint in I),groups=records,count=len(order),minimum=m[order[0]].tolist(),starts=[])
 np.savez('models/'+dst+'.npz',z=z[order],I=i[order],meta=m[order],slot=slot,efl=cfg['efl'],fno=cfg['fno'])
 used=set()
 for j in order:
  group=tuple(m[j,:2])
  if group in used:continue
  name=dst+'_pick'+str(len(used));used.add(group)
  a,b=map(int,group)
  print(name,names[i[j,a]],names[i[j,b]],m[j],flush=True)
  save(name,z[j],i[j],slot,cfg['efl'],cfg['fno'],metadata=m[j].tolist())
  meta['starts'].append(dict(label=name,row=int(j),metadata=m[j].tolist()))
  if len(used)==7:break
 Path('runs/'+dst+'_stats.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
 for spec in sys.argv[1:]:
  a,b,c,*policy=spec.split(',');nominate(a,b,int(c),*policy)
