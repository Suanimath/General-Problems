"""Multi-basin starting lenses via projected Petzval and axial chromatism."""
from evolve import *
def forms(count,seed):
 rng=np.random.default_rng(seed);Z=[];I=[];total=tries=0
 f,d,c=G.T;vd=(d-1)/(f-c)
 high=ok[d[ok]>1.75];low=ok[(vd[ok]>62)&(d[ok]<1.65)];flint=ok[vd[ok]<40]
 while total<count:
  B=4096;tries+=B
  common=rng.integers(3,size=(B,1));sym=common==0
  a=rng.choice(ok,(B,8))
  h=rng.choice(high,(B,8));p=rng.choice(low,(B,8));q=rng.choice(flint,(B,8))
  selector=rng.integers(7,size=(B,8))
  i=np.where(selector<=1,h,np.where(selector==2,p,np.where(selector==3,q,a)))
  i=np.where(sym & (np.arange(8)>3),i[:,::-1],i)
  N=d[i];u=vd[i]
  # thin reduced powers, a mix of reversed telephoto and Gauss-like bending
  z=rng.normal(size=(B,8))*rng.uniform(1.3,5.,(B,1))
  z+=np.where(common==1,np.array([-2.,-1.,2.,1.5,2.,-2.,2.,-1.]),0.)
  z=np.where(sym & (np.arange(8)>3),z[:,::-1]+rng.normal(size=z.shape)*.6,z)
  M=np.stack([1/N,40./u,np.ones_like(u)],axis=1)
  rhs=np.column_stack([rng.normal(0,.07,B),rng.normal(.35,.55,B),rng.uniform(-.3,2.,B)])
  H=M@M.transpose(0,2,1)+np.diag([.001,.015,.04])
  z-=(M.transpose(0,2,1)@np.linalg.solve(H,M@z[:,:,None]-rhs[:,:,None]))[:,:,0]
  power=z/(N-1.)
  bend=rng.normal(size=(B,8))*rng.uniform(1.,3.,(B,1))+rng.uniform(-.8,4.,(B,1))*np.linspace(1,-1,8)
  bend=np.where(sym & (np.arange(8)>3),-bend[:,::-1]+rng.normal(size=bend.shape)*.2,bend)
  curv=np.stack([bend+.5*power,bend-.5*power],axis=-1).reshape(B,16)
  contact=rng.random((B,7))<.32
  if MODE<8:contact[:,MODE-1]=False
  # For near contacts, shift both surfaces of each glass, preserving isolated powers.
  for j in range(7):
   adj=np.where(contact[:,j],.5*(curv[:,2*j+2]-curv[:,2*j+1]),0)
   curv[:,2*j:2*j+2]+=adj[:,None];curv[:,2*j+2:2*j+4]-=adj[:,None]
  air=np.where(contact,.05,np.minimum(12.,rng.exponential(2.6,(B,7))))
  thick=np.minimum(13.,rng.exponential(2.8,(B,8))+2.1)
  if MODE<8:air[:,MODE-1]+=rng.uniform(.5,7.,B)
  t=np.empty((B,15));t[:,::2]=thick;t[:,1::2]=air
  frac=rng.uniform(.1,.9,B)
  x=np.ones(B);y=np.zeros(B);px=np.zeros(B);py=np.ones(B);Xs=[];Ys=[]
  for j in range(16):
   Xs.append(x);Ys.append(y);p=(-1)**j*(N[:,j//2]-1.)*curv[:,j]*.01
   px=px-p*x;py=py-p*y
   if MODE==j+8:s=x;b=y
   if j==15:break
   step=t[:,j]/(1 if j%2 else N[:,j//2])
   if MODE<8 and j==2*MODE-1:s=x+step*px*frac;b=y+step*py*frac
   x=x+px*step;y=y+py*step
  scale=-efl*px
  idx=np.flatnonzero((scale>.43)&(scale<2.2)&(s>.22)&(x>.27)&(x<1.7)&((t.sum(1)*scale+efl*x)<108.))
  X=np.stack(Xs,axis=1)[idx];Y=np.stack(Ys,axis=1)[idx]
  r=abs(X)*efl/(2*fnum*scale[idx,None])+.57735*abs(Y-X*(b[idx]/s[idx])[:,None])
  use=np.max(abs(curv[idx])*(r*.01),axis=1)<.88
  ix=idx[use]
  Z.append(np.column_stack([curv[ix],t[ix],10.*frac[ix],np.zeros(len(ix))]))
  I.append(i[ix]);total+=len(ix)
  if tries>1.e6:raise RuntimeError((total,tries))
 print('screened',total,'of',tries)
 return np.vstack(Z)[:count],np.vstack(I)[:count]
def survey(tag,N,seed):
 Z,I=forms(N*2,seed)
 rows=[]
 for j in range(0,len(Z),448):
  x=Z[j:j+448];i=I[j:j+448]
  y=search.rank(x,i,0,.001,3)
  ok=np.flatnonzero(y<2500)
  if len(ok):rows.append((x[ok],i[ok],y[ok]))
  pace(cp)
 z,i,c=map(np.concatenate,zip(*rows))
 print('traceable',len(z),'of',len(Z))
 ix=np.argsort(c)[:N]
 search.stage(z[ix],i[ix],tag,[(0,.002,65,3),(1,.014,64,3),(1,.052,57,3)],360)
if __name__=='__main__':survey(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
