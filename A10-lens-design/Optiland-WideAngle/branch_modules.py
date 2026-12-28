"""Exchange the number of thick elements within two independent ABCD blocks.

One two-element module becomes a single thick lens and a different single
becomes an air-spaced pair.  No surface outside these three original
elements is adjusted.  The external principal planes, d-line matrix, stop
conjugacies, track and paraxial BFD are analytically preserved.
"""
from branch_forms import *
bulk=json.loads(Path('runs/bulk_power.json').read_text())['known']
usable=np.array([i for i in ok if names[i] in bulk and max(bulk[names[i]])<.016])
family=usable[np.unique(G[usable].round(9),axis=0,return_index=True)[1]]
tree=cKDTree(coords[family])

def matrix_group(z,i,lo,hi,w=1):
 p,t=terms(z,i,w)
 return matrix(p[...,2*lo:2*hi],t[...,2*lo:2*hi-1])
def sphere(p,n):return p/(n-1.)
def split(H,x,e,y,p):
 # Four interface sequence K(w) T(y) K(q) T(e) K(p) T(x) K(u).
 b=x+e*(1.-p*x)
 if np.min(abs(b*y))<1.e-10:raise ArithmeticError('singular split')
 q=(b+y*(1.-p*x)-H[0,1])/(b*y)
 D=1.-p*x-q*b;A=1.-e*p-y*(p+q*(1.-e*p))
 u=(A-H[0,0])/H[0,1];w=(D-H[1,1])/H[0,1]
 return u,p,q,w
def norm_lens(cfg):
 a=np.asarray(cfg['physical'])
 z=np.r_[100.*a[:16],a[16:31],a[33]*10.,cfg['z'][32]*a[34]]
 return z
def merger(z,i,a):
 # Prioritize low chromatic transfer error and mechanical track change.
 H=matrix_group(z,i,a,a+2);B=H[0,1];n=G[family,1]
 u=(1.-H[0,0])/B;v=(1.-H[1,1])/B
 c=sphere(u,n);d=-sphere(v,n)
 T=z[16+2*a:19+2*a].sum()
 err=np.zeros(len(family))
 for w in [0,2]:
  h=G[family,w];L=matrix(np.stack([c*(h-1.),-d*(h-1.)],1),(n*B/h)[:,None])
  err+=np.linalg.norm((L-matrix_group(z,i,a,a+2,w))*np.array([[1.,.03],[25.,1.]]),axis=(1,2))
 ok=(n*B>2.003)&(abs(c)<.16)&(abs(d)<.16)
 j=np.flatnonzero(ok);rank=np.argsort(err[j]+abs(T-B*n[j])*.002)
 return family[j[rank]],H,T

def sample(src,ref,z0,i0,rng,a,k,N):
 opts,H,T=merger(z0,i0,a)
 if not len(opts):return
 z=np.tile(z0,(N,1));I=np.tile(i0,(N,1))
 pick=opts[(rng.random(N)**3*min(300,len(opts))).astype(int)]
 rand=family[rng.integers(len(family),size=(N,2))]
 _,nb=tree.query(coords[i0[k]],k=120)
 loc=family[nb[(rng.random((N,2))**2.4*120).astype(int)]]
 host=np.where(rng.random((N,2))<.28,i0[k],np.where(rng.random((N,2))<.35,rand,loc))
 h=np.arange(N);host[h[::2],rng.integers(2,size=len(h[::2]))]=i0[k]
 L=matrix_group(z0,i0,k,k+1);n=G[pick,1];n1,n2=G[host,1].T
 t=z0[16+2*k]+(T-H[0,1]*n);r=rng.uniform(.15,.85,N)
 # Keep axial thickness high where possible, and choose an air gap
 # correcting the reduced drift before applying the exact curvature solve.
 s=r/n1+(1.-r)/n2
 e=np.clip((L[0,1]-t*s)/(1.-s),.051,1.8)
 e[::3]=.052
 t1=r*(t-e);t2=t-e-t1
 usable=(t1>.95)&(t2>.95)&(e>0.)
 if not np.any(usable):return
 # Assign safe placeholder lengths to rejected rows before vector algebra.
 t1=np.where(usable,t1,2.);t2=np.where(usable,t2,2.)
 bend=np.where(rng.random(N)<.42,z0[2*k],np.where(rng.random(N)<.63,z0[2*k+1],0.))
 bend=.01*(bend+rng.normal(0.,1.6,N))
 u,p,q,w=split(L,t1/n1,e,t2/n2,bend*(1.-n1))
 merged=[sphere((1.-H[0,0])/H[0,1],n),-sphere((1.-H[1,1])/H[0,1],n)]
 j=0
 gaps=np.r_[z0[16:31],0.].reshape(8,2)[:,1]
 for l in range(8):
  if l==a+1:continue
  if l==k:
   z[:,2*j:2*j+4]=100.*np.column_stack([sphere(u,n1),bend,sphere(q,n2),-sphere(w,n2)])
   z[:,16+2*j:19+2*j]=np.column_stack([t1,e,t2])
   I[:,j:j+2]=host
   if j<6:z[:,16+2*j+3]=gaps[k]
   j+=2
  elif l==a:
   z[:,2*j:2*j+2]=100.*np.column_stack(merged)
   z[:,16+2*j]=H[0,1]*n;I[:,j]=pick
   if j<7:z[:,17+2*j]=gaps[a+1]
   j+=1
  else:
   z[:,2*j:2*j+2]=z0[2*l:2*l+2]
   z[:,16+2*j]=z0[16+2*l];I[:,j]=i0[l]
   if j<7:z[:,17+2*j]=gaps[l]
   j+=1
 assert j==8
 slot=ref['slot']+int(k<ref['slot'])-int(a<ref['slot'])
 usable &= (abs(z[:,:16]).max(axis=1)<16.)
 z=z[usable];I=I[usable]
 if not len(z):return
 n=len(z);p,t=terms(z,I)
 X=matrix(p,t);Y=matrix_group(z,I,0,slot)
 err=np.maximum(abs(X-matrix_group(z0,i0,0,8)).max((1,2)),abs(Y-matrix_group(z0,i0,0,ref['slot'])).max((1,2)))
 err=np.maximum(err,abs(z[:,16:31].sum(1)-z0[16:31].sum()))
 assert err.max()<1.e-9
 a0=ref['physical'];x=np.full(n,a0[32]/a0[35]);y=np.full(n,-.5*a0[36]/a0[35])
 v=np.zeros(n);w=np.full(n,.5);R=[]
 for j in range(16):
  R.append(abs(x)+abs(y));v-=p[:,j]*x;w-=p[:,j]*y
  if j<15:x+=t[:,j]*v;y+=t[:,j]*w
 R=np.stack(R,axis=-1)
 ca=np.max(.01*R*abs(z[:,:16]),axis=1)
 p0,_=terms(z0,i0);S0=np.sum(p0/np.repeat(G[i0,1],2))
 pet=np.sum(p/np.repeat(G[I,1],2,axis=1),axis=1)
 chrom=np.zeros(n)
 for b in (0,2):
  dif=matrix_group(z,I,0,8,b)-matrix_group(z0,i0,0,8,b)
  chrom+=np.linalg.norm(dif*np.array([[1.,.03],[25.,1.]]),axis=(1,2))
 rank=chrom+.5*abs(pet-S0)+.05*np.maximum(0.,ca-.94)
 admissible=np.flatnonzero(ca<1.065)
 opt=admissible[np.argsort(rank[admissible])]
 sel=np.r_[opt[:85],rng.permutation(opt[85:])[:55]].astype(int)
 if len(sel):
  m=np.column_stack([np.full(n,a),np.full(n,k),ca,err,chrom,rank])
  return slot,z[sel],I[sel],m[sel]

def generate(src,tag,n,seed):
 assert tag.startswith('branch_')
 ref=json.loads(Path('models/'+src+'.json').read_text());assert ref['slot']==4
 z=norm_lens(ref);_,i=load(src)
 rng=np.random.default_rng(seed)
 rows={3:[],4:[],5:[]}
 for a in [0,1,2,4,5,6]:
  for k in range(8):
   if k in (a,a+1):continue
   q=sample(src,ref,z,i,rng,a,k,n)
   if q:rows[q[0]].append(q[1:])
 result=dict(source=src,seed=seed,budget=n,attempts=n*36,branches={})
 for slot,r in rows.items():
  if not r:continue
  Z,I,m=map(np.concatenate,zip(*r));j=rng.permutation(len(Z));Z=Z[j];I=I[j];m=m[j]
  check=np.stack([physical(b,c,slot,ref['efl'],ref['fno']) for b,c in zip(Z,I)])
  delta=abs(check[:,[31,32,33,35,36]]-np.asarray(ref['physical'])[[31,32,33,35,36]]).max(0)
  track=abs(check[:,16:32].sum(1)-np.sum(ref['physical'][16:32])).max()
  assert max(track,delta.max())<1.e-8
  count={f'{int(k[0])+1}+{int(k[0])+2}->{int(k[1])+1}':int(v)for k,v in zip(*np.unique(m[:,:2],axis=0,return_counts=True))}
  result['branches'][slot]=dict(size=len(Z),max_abcd=float(m[:,3].max()),paraxial_deltas=delta.tolist(),max_track=track,operations=count)
  print(slot,result['branches'][slot],flush=True)
  np.savez('models/'+tag+str(slot)+'.npz',z=Z,I=I,meta=m,slot=slot,efl=ref['efl'],fno=ref['fno'])
 Path('runs/'+tag+'_proof.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':generate(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
