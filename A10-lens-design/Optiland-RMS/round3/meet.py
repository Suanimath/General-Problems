"""Use the profiled single-glass ray responses as a multiple-choice least-squares model.
Each branch is an *approximate* 3+3 search over an explicit, reproducible subcatalog.
All retained designs are reoptimized with full coupled Snell tracing.
"""
from sweep3 import *
from scipy.stats import spearmanr
from collections import Counter
def dictionary(data,strength):
 q=np.load('models/'+data+'.npz')
 J,F,b,r,U=q['I'],q['F'].astype(float),int(q['base']),q['anchor'],q['z']
 B=J[b];count=len(J)//6
 cols=J.reshape(6,count,6)[np.arange(6),:,np.arange(6)]
 assert cols.shape==(6,count)
 raw=F[:,:-41]*1.e3
 # A different linearization is used to optimally align residuals, never to score a lens.
 levels=np.linalg.norm(raw,axis=1)
 raw[levels>4.]=0.
 if strength:
  D=r[1:,:-41]
  W=np.diag(np.array([1.]*12+[.3]*12+[1.])*strength)
  L=np.linalg.solve(D@D.T+W**2,D)
  raw=raw-(raw@L.T)@D
 ref=raw[b];delta=(raw-ref).reshape(6,count,-1)
 original=cols==B[:,None];assert (original.sum(1)==1).all()
 delta[original]=0.
 x=pack(U,J)[:,:25]
 return B,cols,ref,delta,levels.reshape(6,-1),x[b],(x-x[b]).reshape(6,count,-1)
def assess(cols,v,r,path):
 # Pair and quartet data are validation sets for this additive model, not labels to fit.
 labels=np.full((6,len(G)),-1,dtype=int)
 labels[np.arange(6)[:,None],cols]=np.arange(cols.shape[1])
 d=np.load('models/'+path+'_ranks.npz');j=d['I'][d['short']];cost=d['final']
 t=labels[np.arange(6),j];sel=np.flatnonzero((t>=0).all(1)&(cost<1.))
 est=np.linalg.norm(r+v[np.arange(6),t[sel]].sum(1),axis=1)
 n=min(60,len(sel));best=cost[sel[np.argsort(est)[:n]]].min()
 print('prior',path,'n',len(sel),'rank corr',round(float(spearmanr(est,cost[sel]).statistic),6),'best in predicted',n,best,'best overall',cost[sel].min())
def choose(B,cols,ref,v,levels,K,penalty):
 # Regress against low-dimensional, physically observed glass response directions.
 # Keep both small uncorrected amplitudes and changes cancellable by the other lenses.
 basis=[]
 for p in range(6):
  loc=v[p,levels[p].argsort()[:160]]
  normal=loc@loc.T
  val,U=np.linalg.eigh(normal);U=U[:,-5:]
  basis.append((U.T@loc)/np.sqrt(np.maximum(1.e-15,val[-5:,None])))
 ids=[]
 for p in range(6):
  S=np.vstack([basis[l]for l in range(6)if p!=l]);V=v[p]+ref
  proj=V@S.T
  measure=(V*V).sum(1)-np.einsum('ij,ji->i',proj,np.linalg.solve(S@S.T+np.eye(len(S))*penalty,proj.T))
  measure[levels[p]>1.2]=np.inf
  pick=np.r_[np.where(cols[p]==B[p])[0],levels[p].argsort()[:K//3],np.argsort(measure)]
  take=np.array(list(dict.fromkeys(pick.tolist()))[:K])
  assert np.isfinite(measure[take]).all()
  ids.append(take)
  print('choices',p,len(take),float(levels[p,take].max()),'unconditional ranks',levels[p].argsort().argsort()[take][-7:])
 return ids
def half(take,v):
 return np.stack(np.meshgrid(*[take[l]for l in v],indexing='ij'),axis=-1).reshape(-1,3)
def match(V,r,take,order):
 p,s=order[:3],order[3:]
 L=half(take,p);R=half(take,s)
 # From these dictionaries build a matrix of squared costs without materializing all pairs.
 y=cp.asarray(V)
 def total(slots,idx):
  return sum(y[l,cp.asarray(idx[:,j])]for j,l in enumerate(slots))
 pace(cp)
 a=total(p,L)+cp.asarray(r);b=total(s,R)
 n=cp.sum(b*b,axis=1)
 c=cp.full(len(R),cp.inf);m=cp.zeros(len(R),cp.int64)
 i=[];vals=[];ar=cp.arange(len(R))
 for j in range(0,len(a),256):
  pace(cp)
  x=a[j:j+256];d=2*x@b.T
  d+=cp.sum(x*x,axis=1)[:,None];d+=n[None,:]
  h=cp.argmin(d,axis=1)
  i.append(h);vals.append(d[cp.arange(len(h)),h])
  g=cp.argmin(d,axis=0);w=d[g,ar]
  m=cp.where(w<c,g+j,m);c=cp.minimum(c,w)
 i0=np.r_[np.arange(len(a)),m.get()];i1=np.r_[cp.concatenate(i).get(),np.arange(len(b))]
 est=np.sqrt(np.maximum(0.,np.r_[cp.concatenate(vals).get(),c.get()]))
 out=np.column_stack((L[i0],R[i1]))[:,np.argsort(order)]
 chk=np.linspace(0,len(est)-1,233,dtype=int)
 exact=np.linalg.norm(V[np.arange(6),out[chk]].sum(1)+r,axis=1)
 assert abs(exact-est[chk]).max()<1.e-8
 print('matrix',len(L),len(R),'predicted',est.min(),'crosscheck',abs(exact-est[chk]).max())
 return out,est
def diversify(t,J,c,K,seen):
 selected=[];pool=[];groups=Counter()
 for k in c.argsort():
  key=tuple(J[k])
  if key in seen:continue
  seen.add(key)
  trio=tuple(key[j]for j in (2,3,4))
  if groups[trio]<8 and len(selected)<K:selected.append(k);groups[trio]+=1
  elif len(pool)<K:pool.append(k)
  if len(selected)==K:break
 return np.array((selected+pool)[:K],dtype=int)
def run(source,tag,K,budget):
 rng=np.random.default_rng(539901)
 known=set()
 for path in ['scan','qt','combine','tricolor','treeB','shellair','hinge']:
  file=Path('models/'+path+'_ranks.npz')
  if file.exists():known.update(map(tuple,np.load(file)['I']))
 print('previous glass combinations',len(known))
 batches=[]
 for strength,penalty,order in [(0.,.045,[0,2,5,1,3,4]),(4.e-6,.006,[0,3,4,1,2,5])]:
  base,cols,ref,V,levels,z,dz=dictionary(source,strength)
  print('strength',strength,'reference',np.linalg.norm(ref))
  for run0 in ['combine','qt']:assess(cols,V,ref,run0)
  take=choose(base,cols,ref,V,levels,K,penalty)
  candidates,pred=match(V,ref,take,order)
  J=cols[np.arange(6),candidates]
  prior=known.copy()
  sel=diversify(candidates,J,pred,budget,prior)
  candidates=candidates[sel];J=J[sel]
  known.update(map(tuple,J))
  steps=dz[np.arange(6),candidates].sum(1)
  norm=np.max(abs(steps)*np.r_[[1.]*12,[.33]*12,[1.]],axis=1)
  s=np.minimum(1.,1.4/np.maximum(1.e-6,norm))*rng.uniform(.55,1.,len(J));s[::3]=0.
  Z=transport(z+steps*s[:,None],np.full_like(G[J],1.65),G[J])
  print('batch',len(sel),'changes',np.bincount((J!=base).sum(1)),np.quantile(pred[sel],[0,.25,.5,1]))
  batches.append((Z,J,pred[sel],np.full(len(J),strength)))
 Z,J,c,a=map(np.concatenate,zip(*batches))
 assert len(Z)==len(np.unique(J,axis=0))
 np.savez('models/'+tag+'_raw.npz',z=Z,I=J,pred=c,damping=a)
 sweep(Z,J,tag,1216)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))

