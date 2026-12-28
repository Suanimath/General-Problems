"""Symplectic first-order surgery on air-spaced spherical lens blocks.

A three-surface solve keeps the exact d-line ABCD of the chosen block.
Candidates therefore start with fixed focal length, BFD, paraxial pupils
and unrestricted orientation/order choices inside the block.
"""
from model import *
from itertools import permutations

def matrix(power,ell):
 shape=power.shape[:-1];one=np.ones(shape);zero=np.zeros(shape)
 a,b,c,d=one,zero,zero,one
 for j in range(power.shape[-1]):
  c=c-power[...,j]*a;d=d-power[...,j]*b
  if j+1<power.shape[-1]:
   a=a+ell[...,j]*c;b=b+ell[...,j]*d
 return np.stack([a,b,c,d],axis=-1).reshape(shape+(2,2))

def channel(p,t,k,h):
 r=p[...,k:h+1].copy();r[...,0]=0.;r[...,-1]=0.
 return matrix(r,t[...,k:h])

def complete(p,t,H,m):
 X=channel(p,t,0,m);Y=channel(p,t,m,p.shape[-1]-1)
 den=X[...,0,1]*Y[...,0,1]
 if np.any(abs(den)<1.e-10) or abs(H[0,1])<1.e-10:raise ArithmeticError('singular conjugate')
 p[...,m]=((Y@X)[...,0,1]-H[0,1])/den
 core=Y.copy()
 core[...,0]-=p[...,m,None]*Y[...,1]
 A=core@X
 p[...,0]=(A[...,0,0]-H[0,0])/H[0,1]
 p[...,-1]=(A[...,1,1]-H[1,1])/H[0,1]

def terms(z,i,w=1):
 N=G[i,w]
 p=z[...,:16]*np.repeat(N-1.,2,axis=-1)*np.tile([1.,-1.],8)*.01
 t=z[...,16:31].copy();t[...,::2]/=N
 return p,t

def reorder(rng,label,B,offset,m):
 z0,i0=load(label);e=offset//2
 p0,t0=terms(z0,i0);H=matrix(p0[offset:offset+8],t0[offset:offset+7])
 z=np.tile(z0,(B,1));i=np.tile(i0,(B,1));idx=np.arange(B)[:,None]
 # Change the order and/or orientation of the four glasses.
 order=np.tile(np.arange(4),(B,1))
 pairs=np.argsort(rng.random((B,4)),axis=1)
 order[idx,pairs]=np.column_stack([pairs[:,1],pairs[:,0],pairs[:,2:]])
 group=np.arange(B)%5
 order[group==0]=pairs[group==0]
 order[group>=3]=np.arange(4)
 flip=rng.random((B,4))<np.where(group[:,None]<2,.04,.29)
 flip[np.where(group==3)[0],pairs[group==3,0]]=True
 a=e+order
 i[:,e:e+4]=i0[a]
 z[:,16+offset:24+offset:2]=z0[16+2*a]
 old=z0[:16].reshape(8,2)[a]
 c=np.where(flip[:,:,None],-old[:,:,::-1],old)
 # Redistribute bending or equivalent power, preserving all three ABCD degrees.
 c+=rng.standard_normal((B,4,1))*rng.uniform(.05,1.55,(B,1,1))
 c[group==4]+=rng.standard_normal((np.sum(group==4),4,2))*1.1
 z[:,offset:offset+8]=c.reshape(B,8)
 p,t=terms(z,i);P=p[:,offset:offset+8];T=t[:,offset:offset+7]
 complete(P,T,H,m)
 z[:,offset:offset+8]=P*100.*np.tile([1.,-1.],4)/np.repeat(G[i[:,e:e+4],1]-1.,2,axis=1)
 # Check exact refracting-power reconstruction, rather than using P twice.
 p,t=terms(z,i)
 errs=abs(matrix(p[:,offset:offset+8],T)-H).max(axis=(1,2))
 assert not (errs[np.max(abs(z[:,:16]),axis=1)<18.]>1.e-8).any()
 # First-order ray envelope plus colour and Petzval proxy for the seed queue.
 cfg=json.loads(Path('models/'+label+'.json').read_text());q=np.array(cfg['physical'])
 scale=q[34];rad=q[32]/q[35]/scale;chief=-q[36]/q[35]/scale
 x=np.full(B,rad);y=np.full(B,.5*chief);dx=np.zeros(B);dy=np.full(B,.5)
 radii=[]
 for j in range(16):
  radii.append(abs(x)+abs(y))
  dx-=x*p[:,j];dy-=y*p[:,j]
  if j<15:
   x+=t[:,j]*dx;y+=t[:,j]*dy
 ca=np.max(abs(z[:,:16])*np.array(radii).T*.01,axis=1)
 pet=np.sum(p/np.repeat(G[i,1],2,axis=1),axis=1)
 pet0=np.sum(p0/np.repeat(G[i0,1],2))
 chrom=np.zeros(B)
 for w in (0,2):
  A=matrix(*terms(z,i,w));A0=matrix(*terms(z0,i0,w))
  chrom+=np.linalg.norm((A-A0)*np.array([[1.,.03],[25.,1.]]),axis=(1,2))
 quality=chrom+.28*abs(pet-pet0)
 feasible=(ca<1.05)&(abs(z[:,:16]).max(axis=1)<16.)&(np.max(abs(z[:,:16]-z0[:16]),axis=1)>1.)
 meta=np.column_stack([group,ca,quality,errs,np.full(B,e),np.full(B,m)])
 return z[feasible],i[feasible],meta[feasible]

def tree(label,tag,N,seed):
 assert tag.startswith('branch_')
 rng=np.random.default_rng(seed);results=[]
 for off in (0,8):
  for m in (2,3,4,5):
   z,i,w=reorder(rng,label,N,off,m)
   for typ in range(5):
    j=np.flatnonzero(w[:,0]==typ);idx=j[np.argsort(w[j,2])]
    use=np.r_[idx[:32],rng.permutation(idx[32:])[:32]].astype(int)
    if len(use):results.append((z[use],i[use],w[use]))
 z,i,w=map(np.concatenate,zip(*results))
 ix=rng.permutation(len(z));z,i,w=z[ix],i[ix],w[ix]
 q0=json.loads(Path('models/'+label+'.json').read_text())
 a0=np.array(q0['physical'])
 check=np.stack([physical(a,b,q0['slot'],q0['efl'],q0['fno']) for a,b in zip(z,i)])
 dif=abs(check[:,31:]-a0[31:]).max(axis=0)
 diff_t=abs(check[:,16:32].sum(1)-a0[16:32].sum()).max()
 summary=dict(source=label,seed=seed,attempts=8*N,retained=len(z),abcd_maximum_error=w[:,3].max(),
              bfd_radius_stopfrac_scale_A_B_max_error=dif.tolist(),total_length_max_error_mm=diff_t,
              operation_counts=np.bincount(w[:,0].astype(int)).tolist())
 print(summary)
 assert dif.max()<1.e-8 and diff_t<1.e-8
 np.savez('models/'+tag+'.npz',z=z,I=i,meta=w,slot=q0['slot'],efl=q0['efl'],fno=q0['fno'])
 Path('runs/'+tag+'_proof.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':tree(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
