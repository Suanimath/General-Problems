"""Post-nonlinear superposition in ray space, conditioned on the active mechanical set."""
from response import *
def pool(records,which=0,n=260,seed=47001):
 rng=np.random.default_rng(seed)
 q=np.load("models/"+records+".npz")
 F=q['F'].astype(float);B=int(q['base']);J=q['I'];r=q['anchor'];U=q['z']
 count=len(F)//6;X=pack(U,J)[:,:25]
 assert B<len(F) and X.shape==(6*count,25)
 mask=r[0,-41:-1]>-.0004
 F[:,-41:-1]*=mask*.016;F[:,-1]=0.
 F[:, -41:-1]=np.maximum(F[:,-41:-1],0.)
 R=F*1000.
 valid=np.linalg.norm(R,axis=1)<3.
 base=J[B]
 if which:
  # Align each residual to the reference system's tangent space before adding.
  D=r[1:].copy();D[:,-1]=0.;D[:,-41:-1]*=.013*mask
  diag=np.array([1.]*12+[.3]*12+[1.])
  W=np.diag((6.e-6*diag)**2)
  T=-np.linalg.solve(D@D.T+W,D).T
  R=R+(R@T)@D
 R=cp.asarray(R.reshape(6,count,-1))
 R0=R.reshape(len(F),-1)[B]
 pick=[]
 for l,m in combinations(range(6),2):
  pace(cp)
  a=R[l]-R0;b=R[m]
  val=cp.sum(a*a,1)[:,None]+cp.sum(b*b,1)[None,:]+2*a@b.T
  for j,ix in [(l,0),(m,1)]:
   ok0=valid[j*count:(j+1)*count]&(J[j*count:(j+1)*count,j]!=base[j])
   if ix==0:val[cp.asarray(~ok0),:]=cp.inf
   else:val[:,cp.asarray(~ok0)]=cp.inf
  # Include reciprocal winners for both columns so a good glass family
  # cannot consume the entire shortlist.
  inds=cp.argpartition(val.ravel(),n)[:n]
  ends=cp.concatenate([cp.arange(count)*count+val.argmin(axis=1),count*val.argmin(axis=0)+cp.arange(count)])
  ordered=ends[cp.argsort(val.ravel()[ends])[:n]]
  inds=cp.unique(cp.concatenate([inds,ordered]))
  inds=inds[cp.isfinite(val.ravel()[inds])]
  i0,i1=np.divmod(inds.get(),count);i0+=l*count;i1+=m*count
  score=cp.sqrt(cp.maximum(0.,val.ravel()[inds])).get()
  print('pair',l+1,m+1,len(score),'pred',np.round(np.quantile(score,[0,.5]),6))
  pick.append(np.column_stack((i0,i1,score)))
 pair=np.vstack(pick)
 p0,p1=pair[:,:2].astype(int).T
 pairs=J[p0]+J[p1]-base
 ratio=np.clip(rng.normal(1.,.25,len(pairs)),0.,1.)
 # Overwrite an unreliable geometry sum with an exact d-line transfer when
 # the predicted displacements are large, retaining the same discrete pair.
 delta=X[p0]+X[p1]-2*X[B]
 norm=np.max(np.abs(delta)*np.r_[[1.]*12,[.25]*12,[1.]],axis=1)
 ratio=ratio*np.minimum(1.,1.6/np.maximum(norm,1.e-10));ratio[::4]=0.
 Z=transport(X[B]+delta*ratio[:,None],np.full_like(G[pairs],1.65),G[pairs])
 return Z,pairs,pair[:,2]
def run(src,tag,n):
 proposals=[pool(src,j,n,47001+j)for j in range(2)]
 z,j,v=map(np.concatenate,zip(*proposals))
 _,sel=np.unique(j,axis=0,return_index=True)
 print('unique pairs',len(sel),'over',15*(len(unique())-1)**2)
 np.savez('models/'+tag+'_raw.npz',I=j[sel],u=z[sel],v=v[sel])
 sweep(z[sel],j[sel],tag,1250)
if __name__=="__main__":run(*sys.argv[1:3],int(sys.argv[3]))

