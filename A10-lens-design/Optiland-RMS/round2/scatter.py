"""Petzval balanced initializations and saddle perturbations."""
from transfer import *
def family(n,seed):
 rng=np.random.default_rng(seed)
 f,nd,c=G.T;ab=(nd-1)/(f-c);D=ok[ab[ok]>63];H=ok[nd[ok]>1.8]
 XA=np.array([names.index(t)for t in ['LZOS:Bassarab','NSG:Pilkington-Optiwhite','MISC:Vogt-5ppm']])
 zlist=[];ilist=[]
 anchors=[load(t) for t in ['best','L11','d29','m308','s06','endproj320']]
 while len(zlist)<n:
  if len(zlist)%2:
   # Draw reduced element powers on the null-plane of Petzval curvature and thin chromatic power.
   i=rng.choice(ok,6)
   i[rng.integers(6)]=rng.choice(D)
   i[rng.integers(6)]=rng.choice(H)
   j=rng.choice([1,2,3,4])
   i[j]=rng.choice(XA,p=[.75,.15,.1])
   powers=rng.uniform(1.,5.,6)*rng.choice([[1,-1,1,-1,1,-1],[-1,1,-1,1,-1,1],[1,-1,1,1,-1,1],[1,1,-1,-1,1,1]])
   V=np.stack((1/nd[i],40/ab[i]))
   powers-=V.T@np.linalg.solve(V@V.T+np.eye(2)*.015,V@powers)
   powers+=rng.uniform(.01,.25)
   bend=rng.normal(size=6)*1.9+np.linspace(1.,-1.,6)
   delta=.5*powers/(nd[i]-1)
   curv=np.stack([bend+delta,bend-delta],axis=1).ravel()
   thick=rng.uniform(2.,7.,6);air=np.minimum(17.,rng.exponential(4.,6))
   z=np.r_[curv,np.stack([thick,air],axis=1).ravel()[:-1],rng.uniform(.2,9.8),0.]
  else:
   a,g=anchors[rng.integers(len(anchors))];i=g.copy()
   for l in rng.choice(6,rng.integers(1,5),False):
    i[l]=rng.choice(ok) if rng.random()<.5 else nbr[g[l],rng.integers(255)]
   z=transport(a,G[g],G[i])
   # Split one large element with a near-null pair, remove one thin end.
   if rng.random()<.46:
    end=rng.choice([0,5])
    k=rng.choice([1,2,3,4])
    t=z[12+2*k];u=rng.uniform(.26,.74)
    j=np.delete(np.insert(np.arange(6),k,k),end if end==0 else 6)
    r=np.insert(z[:12],2*k+1,[0.,0.]);r[2*k+1:2*k+3]=rng.uniform(-6,6)
    d=np.r_[z[12:12+2*k],u*t,.05,(1-u)*t,z[13+2*k:23]]
    z[:12]=r[2:] if end==0 else r[:-2]
    z[12:23]=d[2:] if end==0 else d[:-2]
    i=i[j]
   z[:12]+=np.repeat(rng.normal(size=6)*rng.uniform(.3,1.7),2)
   z[12:23]*=np.exp(.23*rng.normal(size=11));z[23]=rng.uniform(.02,9.98)
  if loss(z,G[i],0)<4200:zlist.append(z);ilist.append(i)
 return np.stack(zlist),np.stack(ilist)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2])
 print('seed',seed,n,MODE)
 z,I=family(n,seed)
 print('constructed')
 z,c=optimize(z,I,[(0,.003,64,.3),(0,.01,50,.65),(5,.03,55),(4,.25,50)])
 good=np.flatnonzero(np.isfinite(c)&(c<5))
 print('survival',len(good),np.nanquantile(c,[0,.05,.5]))
 record(z[good],I[good],c[good],'s%d_%d'%(MODE,seed))
