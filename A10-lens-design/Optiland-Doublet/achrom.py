"""Analytical simultaneous axial and lateral achromatization at first order.
Para. y coordinates at the four interfaces are 1,a,b,A. The first lens
power p and the conjugate chief column are outputs, hence no root solver.
"""
from base import *
def synth(i,a,eta,A,r,slot,frac,efl=100.9):
 n,m=N[i].T;q=V[i[:,0]]/V[i[:,1]];b=a+(a/q-a)*eta;F=1/efl
 t2=(b-A-m/(q*a)*(b*(a-1)/n+(b-a)*(a+r*(q*b-a))))/F
 W=A*F+(b-A)**2/t2;U=r/(1-r)*q*W;t1=(1-a)**2/U
 p=-(U+q*W)/(a-q*b);g=(a-b)/p
 e=t1/n;d=t2/m
 P=(1-a)/e;Q=(p-P)/a
 J=((b-A)/d-p)/b;K=(F-(b-A)/d)/A
 phi=J+K-d*J*K
 c=np.array([P/(n-1),-Q/(n-1),J/(m-1),-K/(m-1)])
 h2=(b*e+g)/a;h3=(A*h2+d)/b
 anchor=np.choose(slot,[0.,e/a,h2/b,h3/A,(e+frac*(h2-e))/(a+frac*(b-a))])
 y=np.array([np.ones_like(a),a,b,A])
 h=np.array([np.zeros_like(a),e,h2,h3])-anchor*y
 rad=y*6.25+abs(h)*.05241
 ok=(t2>1.6)&(t1>1.6)&(g>=0.)&(t1+t2+g<1800.)&(phi*(1.-q)>0)&(np.max(abs(c)*rad,axis=0)<.97)&(np.max(abs(c)*6.25,axis=0)<1.6)
 def sag(c,h):return c*h*h/(1+np.sqrt(np.maximum(.0001,1.-(c*h)**2)))
 r1=np.maximum(rad[0],rad[1]);r2=np.maximum(rad[2],rad[3]);h0=np.minimum(r1,r2)
 gap=g+sag(c[2],h0)-sag(c[1],h0)
 ok&=(gap>-.6)&(t1+sag(c[1],r1)-sag(c[0],r1)>.3)&(t2+sag(c[3],r2)-sag(c[2],r2)>.3)
 z=np.stack((100*c[0],100*c[1],100*c[2],t1*.1,g*.1,t2*.1,np.zeros_like(a),frac,np.full_like(a,efl-100)),axis=1)
 return z,ok
def propose(seed,number,mix='all',pool=None):
 rng=np.random.default_rng(seed);stack=[];n=32768;tot=0;attempts=0
 while tot<number:
  if pool is None:i=unique[rng.integers(len(unique),size=(n,2))]
  else:i=pool[rng.integers(len(pool),size=n)]
  q=V[i[:,0]]/V[i[:,1]]
  if mix in ('pos','neg','left','rod','reverse','narrow'):
   positive=mix in ('pos','reverse')
   i=np.where(((q>1)==positive)[:,None],i,i[:,::-1])
  a=rng.uniform(.22,1.50,n);A=rng.uniform(.58,1.45,n)
  if mix in ('pos','all','neg','narrow'):
   ix=rng.random(n)<.65
   a[ix]=1.-10**rng.uniform(-2.4,-.3,np.sum(ix))
   A[ix]=rng.uniform(.59,1.2,np.sum(ix))
  if mix=='left':a=rng.uniform(.18,.68,n)
  if mix=='reverse':a=rng.uniform(1.03,2.4,n);A=rng.uniform(.59,2.7,n)
  if mix=='rod':a=rng.uniform(.12,.99,n);A=rng.uniform(.60,2.5,n)
  if mix=='narrow':a=rng.uniform(.63,.85,n);A=rng.uniform(.6,.92,n)
  eta=np.exp(rng.uniform(-8.,-.14,n));r=np.exp(rng.uniform(-10.,-.16,n))
  if mix in ('left','rod','reverse','narrow'):r=np.exp(rng.uniform(-4.,-.16,n))
  slot=rng.choice([0,1,2,3,4],n,p=[.35,.18,.15,.17,.15]);frac=rng.uniform(.02,.98,n)
  if mix=='narrow':slot[:]=0
  with np.errstate(all='ignore'):z,ok=synth(i,a,eta,A,r,slot,frac)
  ok&=(np.abs(q-1)>.06)&np.all(np.isfinite(z),axis=1)
  if mix=='rod':ok&=(z[:,3]+z[:,4]+z[:,5]>25)
  stack.append((z[ok],i[ok],slot[ok]));tot+=int(ok.sum());attempts+=n
  if attempts>30e6:break
 print(mix,'trials',attempts,'viable',tot)
 return tuple(np.concatenate(a)[:number] for a in zip(*stack))
def check():
 i0=load('nominal')[1];i=i0[None,:];a,eta,A,r=[np.array([v])for v in [.728585,.041,.7325,.10876]]
 z,ok=synth(i,a,eta,A,r,np.array([0]),np.array([.5]))
 val,viol,info=measure(z[0],i0,0)
 n,m=N[i0];c=info[:4];t=info[4:8]
 def para(d):
  h=np.eye(2);d=[d[0],1.,d[1]]
  for j,(x,u,v)in enumerate(zip(c,[1.,*d],[*d,1.])):
   h[1]-=x*(v-u)*h[0];h[0]+=t[j]/v*h[1]
  return h[0]
 nd=np.array([n,m]);dg=G[i0,0]-G[i0,2];steps=1.e-3
 deriv=(para(nd+dg*steps)-para(nd-dg*steps))/(2*steps)
 print('analytic seed',val,viol,info,'colour derivative',deriv)
 assert np.max(abs(deriv))<1.e-8
if __name__=='__main__':
 check();t0=time.time();src=sys.argv[1];number=int(sys.argv[2]);k=int(sys.argv[3])
 proposals=[propose(k+j,number,mix)for j,mix in enumerate(sys.argv[4:])]
 z,i,s=(np.concatenate(t)for t in zip(*proposals));print(len(z),'seconds',time.time()-t0)
 np.savez('models/'+src+'.npz',z=z,i=i,s=s)
