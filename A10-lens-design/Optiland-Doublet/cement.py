"""Closed-form initialization for a physically shared glass interface.
The extra constraint c1=c2 eliminates one more variable of achrom.synth().
"""
from achrom import *
def generate(seed,number):
 rng=np.random.default_rng(seed);stack=[];n=32768;tot=0;attempts=0;f=100.9
 while tot<number and attempts<4.e6:
  i=unique[rng.integers(len(unique),size=(n,2))]
  p,m=N[i].T;q=V[i[:,0]]/V[i[:,1]];a=1+np.where(rng.random(n)<.8,-1.,1.)*10**rng.uniform(-2.1,-.05,n);A=rng.uniform(.585,1.4,n)
  slot=rng.choice([0,1,3],n,p=[.40,.26,.34]);frac=np.full(n,.5)
  with np.errstate(all='ignore'):
   t2=f*(a-A-m*(a-1)/(q*p));W=A/f+(a-A)**2/t2;Y=m*(a-A)/t2
   H=(p-m)/(a*(1-q));U=((p-1.)*Y+H*q*W)/((m-1.)*p/(1.-a)-H);r=U/(U+q*W)
   z,ok=synth(i,a,np.zeros(n),A,r,slot,frac,efl=f)
   ok&=(abs(z[:,1]-z[:,2])<1.e-6)&(abs(q-1.)>.05)&np.all(np.isfinite(z),axis=1)
  stack.append((z[ok],i[ok],slot[ok]+5));tot+=int(ok.sum());attempts+=n
 print('cement proposals',tot,'trials',attempts)
 return [np.concatenate(v)[:number]for v in zip(*stack)]
if __name__=='__main__':
 z,i,s=generate(int(sys.argv[1]),int(sys.argv[2]))
 for a in range(4):
  u,v,b=measure(z[a],i[a],s[a],1)
  print('example',z[a],s[a],N[i[a]],V[i[a]],u,v)
 np.savez('models/cc.npz',z=z,i=i,s=s)
