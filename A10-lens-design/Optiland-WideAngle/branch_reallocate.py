"""Move an element across the stop, solving both pupil conjugacies analytically."""
from branch_forms import *
meta_bulk=json.loads(Path('runs/bulk_power.json').read_text())['known']
indices=np.array([i for i in ok if names[i] in meta_bulk and meta_bulk[names[i]][0]<.011])
def build_side(rng,n,label,slot,dropped,added):
 z0,i0=load(label);ref=json.loads(Path('models/'+label+'.json').read_text())
 assert ref['slot']==4 and slot in (3,5)
 order=list(range(8));order.remove(dropped);order.insert(added,dropped)
 z=np.tile(z0,(n,1));I=np.tile(i0[order],(n,1))
 p0,l0=terms(z0,i0)
 left=z0[23]*z0[31]*.1;right=z0[23]-left
 L=matrix(p0[:8],l0[:7]);R=matrix(p0[8:],l0[8:])
 # Preserve the original air distances on both sides of the stop.
 # Reallocate t_removed/n as a drift after removing one very weak element.
 S=z0[16:31:2].copy();air=z0[17:31:2].copy()
 if slot==3:
  assert dropped in (1,2) and 4<=added<7
  a=list(air[:3]);a[dropped-1:dropped+1]=[a[dropped-1]+a[dropped]+S[dropped]/G[i0[dropped],1]]
  a+=[air[3]]+list(air[4:])
  a.insert(added-1,.12)
 else:
  assert dropped in (5,6) and 1<=added<4
  a=list(air);a[dropped-1:dropped+1]=[a[dropped-1]+a[dropped]+S[dropped]/G[i0[dropped],1]]
  a.insert(added-1,.15)
 z[:,17:31:2]=a
 z[:,16:31:2]=S[order]
 z[:,:16]=z0[:16].reshape(8,2)[order].ravel()
 # Insert an initially nearly parallel meniscus with the adjacent bending.
 j=2*added;cb=z[0,j-1];ca=z[0,j+2]
 I[:,added]=rng.choice(indices,n)
 I[::5,added]=i0[dropped]
 q=rng.random(n)
 bends=np.where(q<.44,cb,np.where(q<.88,ca,0.))+rng.normal(0.,1.,n)
 z[:,j]=bends+rng.normal(0.,.25,n);z[:,j+1]=bends+rng.normal(0.,.25,n)
 z[:,16+j]=rng.uniform(2.65,4.8,n)
 z[:,16+j-1]=rng.uniform(.09,1.5,n)
 z[:,:16]+=rng.normal(0.,.18,(n,8)).repeat(2,axis=1)
 p,t=terms(z,I);k=2*slot
 for part,start,end,H in [(0,0,k,L),(1,k,16,R)]:
  P=p[:,start:end];T=t[:,start:end-1]
  # Vary the free intermediate face. Every sample in a group has a
  # distinct but deterministic choice of the third compensator.
  choices=[2,(end-start)//2-1,(end-start)//2,end-start-3]
  for h,m in enumerate(choices):complete(P[h::4],T[h::4],H,m)
 z[:,:16]=p*100.*np.tile([1.,-1.],8)/np.repeat(G[I,1]-1.,2,axis=1)
 p,t=terms(z,I)
 leftdef=abs(matrix(p[:,:k],t[:,:k-1])-L).max((1,2))
 rightdef=abs(matrix(p[:,k:],t[:,k:])-R).max((1,2))
 defect=np.maximum(leftdef,rightdef)
 a0=np.array(ref['physical']);scale=a0[34];rad=a0[32]/a0[35]/scale;chief=-a0[36]/a0[35]/scale
 x=np.full(n,rad);y=np.full(n,.5*chief);dx=np.zeros(n);dy=np.full(n,.5)
 radii=[]
 for j in range(16):
  radii.append(abs(x)+abs(y));dx-=x*p[:,j];dy-=y*p[:,j]
  if j<15:x+=t[:,j]*dx;y+=t[:,j]*dy
 ca=np.max(abs(z[:,:16])*np.array(radii).T*.01,axis=1)
 chrom=np.zeros(n)
 for w in (0,2):
  M=matrix(*terms(z,I,w));M0=matrix(*terms(z0,i0,w))
  chrom+=np.linalg.norm((M-M0)*np.array([[1.,.03],[25.,1.]]),axis=(1,2))
 feasible=(ca<1.1)&(abs(z[:,:16]).max(axis=1)<17.)&(defect<1.e-9)
 m=np.column_stack([np.full(n,dropped),np.full(n,added),ca,defect,chrom])
 return z[feasible],I[feasible],m[feasible]
def generate(label,key,slot,seed,n=6000):
 rng=np.random.default_rng(seed);samples=[]
 for a in ([1,2]if slot==3 else[5,6]):
  for b in ([4,5,6]if slot==3 else[1,2,3]):
   z,i,m=build_side(rng,n,label,slot,a,b);print('pair',a,b,'feasible',len(z))
   j=np.argsort(m[:,-1]);j=np.r_[j[:96],rng.permutation(j[96:])[:96]].astype(int)
   if len(j):samples.append((z[j],i[j],m[j]))
 if not samples:raise ValueError('No first-order feasible samples')
 z,i,m=map(np.concatenate,zip(*samples));j=rng.permutation(len(z))
 ref=json.loads(Path('models/'+label+'.json').read_text())
 chk=np.stack([physical(a,b,slot,ref['efl'],ref['fno']) for a,b in zip(z,i)])
 diff=abs(chk[:,31:]-np.array(ref['physical'])[31:]).max(0)
 print('paraxial defect',diff,'retained',len(z));assert diff.max()<1.e-8
 np.savez('models/'+key+'.npz',z=z[j],I=i[j],meta=m[j],slot=slot,efl=ref['efl'],fno=ref['fno'])
if __name__=='__main__':
 generate(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
