"""Profile continuous design changes out of the six spectral glass coordinates."""
from base import *
def allpairs():
 a,b=np.triu_indices(len(unique),1)
 p=unique[a];q=unique[b]
 return np.where((V[p]<V[q])[:,None],np.stack((p,q),1),np.stack((q,p),1))[V[p]!=V[q]]
def glass(h):
 n,v,s=h.reshape(2,3).T;x=(n-1.)/(v*50)
 return np.column_stack((n+(1.-s*.01)*x,n,n-s*.01*x))
def spectral(i):
 return np.stack((N[i],V[i]/50.,(S[i]-.0)*100.),axis=-1).reshape(*i.shape[:-1],6)
def linear(z,i,s):
 h=spectral(i)
 def res(x,m):return evalcpu(x,glass(m),s,k=2)[0][:-NC]
 r=res(z,h);dz=np.eye(9)[:7]*2.e-6;dh=np.eye(6)*1.e-5
 J=np.array([(res(z+x,h)-res(z-x,h))/4.e-6 for x in dz]).T
 T=np.array([(res(z,h+x)-res(z,h-x))/2.e-5 for x in dh]).T
 U=np.linalg.lstsq(J,-T,rcond=1.e-9)[0]
 A=np.column_stack((r,T+J@U))*1000
 return h,U,A.T@A
def generate(files,tag):
 pairs=allpairs();H=spectral(pairs);c=np.full(len(pairs),np.inf);m=np.zeros(len(pairs),int);ops=[]
 for j,file in enumerate(files):
  z,i,s=load(file);h,U,K=linear(z,i,s);ops.append((z,h,U,s))
  for b in range(0,len(H),65536):
   sl=slice(b,b+65536);u=H[sl]-h;v=np.c_[np.ones(len(u)),u]
   cost=((v@K)*v).sum(axis=1)
   # Keep the local predictor bounded far from supporting catalogue records.
   cost+=np.sum((u*np.array([1.2,.75,.12,1.2,.75,.12]))**2,1)**2
   mask=cost<c[sl];m[sl][mask]=j;c[sl][mask]=cost[mask]
  print('projected',file,np.min(c),np.sum(m==j))
 ix=np.argsort(c);j=ix[:64000];z=np.zeros((len(j),9));s=np.zeros(len(j),int)
 for b,(x,h,U,t) in enumerate(ops):
  mask=m[j]==b
  z[mask]=x;z[mask,:7]+=(H[j[mask]]-h)@U.T;s[mask]=t
 np.savez('models/'+tag+'.npz',z=z,i=pairs[j],s=s,c=c[j])
 for a in j[:6]:print(a,*(names[k]for k in pairs[a]),c[a]**.5)
 print('pairs',len(H),'top',np.percentile(c,[0,.001,.01,.1,1,10]))
if __name__=='__main__':generate(sys.argv[2:],sys.argv[1])
