from evolve import *
def draw(rng,N):
 f,n,c=G.T; ab=(n-1)/(f-c)
 crown=ok[ab[ok]>47];flint=ok[ab[ok]<43]
 ed=ok[ab[ok]>69];la=ok[(ab[ok]>41)&(n[ok]>1.72)]
 out=[];ids=[]
 while len(out)<N:
  # Split the powers of three separated groups in multiple ways.
  a,b=rng.choice([1,2,3,4,5],2,replace=False);a,b=sorted((a,b))
  if not a<=3<=b:continue
  groups=[a,b-a,6-b]
  p=np.concatenate([rng.dirichlet(np.ones(k)*1.6)*s for k,s in zip(groups,[3.4,-5.,3.25])])
  p+=rng.normal(0,.65,6);p+=(1.45-p.sum())/6
  i=np.array([rng.choice((crown,ed,la,ok)[rng.integers(4)] if s>0 else (flint,flint,ok)[rng.integers(3)])for s in p])
  bend=rng.normal(0,1.8,6)+np.linspace(1.4,-1.4,6)
  curv=np.column_stack((bend+.5*p/(n[i]-1),bend-.5*p/(n[i]-1))).ravel()
  gaps=rng.uniform(.4,3,5);gaps[[a-1,b-1]]+=rng.uniform(1,7,2)
  d=np.r_[np.column_stack((rng.uniform(2.1,5,5),gaps)).ravel(),rng.uniform(2.5,6)]
  x=np.r_[curv,d,rng.uniform(1,9),0]
  if loss(x,G[i],0)<3200:
   out.append(x);ids.append(i)
 return np.stack(out),np.stack(ids)
if __name__=='__main__':
 rng=np.random.default_rng(711)
 for j in range(int(sys.argv[1])):
  z,I=draw(rng,1024)
  z,c=optimize(z,I,[(0,.003,70),(0,.014,55),(1,.05,60),(1,.5,40)])
  np.savez('survey%d.npz'%j,z=z,I=I,c=c)
  print(j,np.nanquantile(c,[0,.01,.1,.5]),flush=True)
