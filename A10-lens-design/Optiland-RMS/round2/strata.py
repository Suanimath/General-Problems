"""Seed optical forms with coupled curvatures, chromatic power and Petzval constraints."""
import adj
from fast import *
def newforms(n,seed):
 rng=np.random.default_rng(seed)
 Z=[];I=[];count=0;tries=0
 f,d,c=G.T
 V=(d-1)/(f-c)
 classes=[regular,regular,regular,regular[d[regular]>1.8],regular[d[regular]>1.9],
          regular[V[regular]>60],regular[V[regular]>75],regular[(V[regular]>40)&(d[regular]>1.7)]]
 Atyp=[names.index(t) for t in ['LZOS:Bassarab','NSG:Pilkington-Optiwhite','MISC:Vogt-5ppm','MISC:Rubin-clear']]
 while count<n:
  B=4096;tries+=B
  i=np.zeros((B,6),dtype=np.int64)
  group=rng.integers(len(classes),size=(B,6))
  for j,sub in enumerate(classes):
   m=group==j;i[m]=rng.choice(sub,m.sum())
  hot=rng.random((B,6))<.135
  i[hot]=rng.choice(Atyp,hot.sum(),p=[.66,.14,.13,.07])
  nd=d[i];nu=V[i]
  # The sum of surface Petzval curvatures is linear. Make it small without fixing a sign sequence.
  thin=nd-1
  modes=np.stack((thin/nd,40*thin/nu,thin),axis=1)
  rhs=np.column_stack((rng.normal(0,.05,B),rng.normal(0,.35,B),rng.uniform(-.55,1.65,B)))
  dif=rng.normal(size=(B,6))*rng.uniform(1.,5.8,(B,1))
  lhs=modes@modes.transpose(0,2,1)+np.diag([.002,.015,.08])
  dif-=(modes.transpose(0,2,1)@np.linalg.solve(lhs,(modes@dif[:,:,None]-rhs[:,:,None])))[:,:,0]
  bend=rng.normal(size=(B,6))*rng.uniform(.7,2.9,(B,1))+rng.uniform(-2.,2.5,(B,1))*np.linspace(1,-1,6)
  curv=np.stack((bend+.5*dif,bend-.5*dif),axis=-1).reshape(B,12)
  # Project common interface curvature onto each random near-contact group.
  contact=rng.random((B,5))<rng.uniform(.1,.7,(B,1))
  if MODE<6:contact[:,MODE-1]=False
  air=np.where(contact,.05,np.minimum(20.,rng.exponential(4.8,(B,5))))
  glass=np.minimum(18.,rng.exponential(4.,(B,6))+2.1)
  if MODE<6:air[:,MODE-1]+=rng.uniform(.4,8,B)
  for j in range(5):
   delta=curv[:,2*j+2]-curv[:,2*j+1]
   if j:delta+=np.where(contact[:,j-1],0.,rng.normal(size=B)*.3)
   q=np.where(contact[:,j],delta,0)*.5
   curv[:,2*j:2*j+2]+=q[:,None];curv[:,2*j+2:2*j+4]-=q[:,None]
  thick=np.empty((B,11));thick[:,::2]=glass;thick[:,1::2]=air
  frac=rng.uniform(.02,.98,B)
  # Trace paraxial marginal and chief pencils. Reject unreal caps and extreme focal lengths.
  a=np.ones(B);b=np.zeros(B);p=np.zeros(B);q=np.ones(B)
  As=[];Bs=[]
  for j in range(12):
   As.append(a);Bs.append(b)
   power=thin[:,j//2]*(-1)**j*curv[:,j]*.01
   p=p-power*a;q=q-power*b
   if MODE==j+6:sa,sb=a,b
   if j==11:break
   step=thick[:,j]/(1. if j%2 else nd[:,j//2])
   if MODE<6 and j==2*MODE-1:sa=a+p*step*frac;sb=b+q*step*frac
   a=a+p*step;b=b+q*step
  scale=-efl*p
  good=np.flatnonzero((scale>.42)&(scale<2.25)&(sa>.25)&(a>.04)&(a<1.54)&((scale*thick.sum(1)+efl*a)<117))
  A=np.stack(As,axis=1)[good];D=np.stack(Bs,axis=1)[good]
  r=abs(A)*efl/(2*fnum*scale[good,None])+.24933*abs(D-A*(sb[good]/sa[good])[:,None])
  useful=np.max(abs(curv[good])*(r*.01),axis=1)<.89
  idx=good[useful]
  z=np.column_stack((curv[idx],thick[idx],10*frac[idx],np.zeros(len(idx))))
  Z.append(z);I.append(i[idx]);count+=len(idx)
  if tries>5e5:raise RuntimeError('insufficient seeds')
 print('pencils',count,'of',tries)
 return np.vstack(Z)[:n],np.vstack(I)[:n]
def run(tag,seed,N):
 z,I=newforms(N,seed)
 print('slot',MODE,'seed',seed)
 # Low-order continuation before returning to the challenge aperture and colors.
 adj.fnum=5.6
 z,_=optimize_gpu(z,I,[(0,.0015,53,.45,1)])
 adj.fnum=4.079
 z,c=optimize_gpu(z,I,[(0,.004,54,.65,1),(5,.014,61,1.,2),(4,.1,48,1.,2)],verbose=True)
 i=diverse(z,I,c,min(384,N//2))
 z,I,c=z[i],I[i],c[i]
 x=pack(z,I);fix=np.isin(I,rare)
 x,v=optimize_gpu(x,None,[(1,.003,78,.75,1,.001,0),(4,.009,89,1.,2,.002,0),(6,.07,95,1.,2,.004,0)],fix=fix,verbose=True)
 y,pen=evaluate(x,None,13)
 s=np.hypot(y,.07*pen)
 print('dense',np.round(np.nanquantile(s,[0,.01,.1,.5]),6))
 for j in s.argsort()[:2]:print(j,round(y[j],5),round(pen[j],5),np.round(x[j,25::3],3))
 np.savez('models/'+tag+'.npz',z=z,I=I,x=x,fixed=fix,c=s,relaxed_um=y,penalty_um=pen)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
