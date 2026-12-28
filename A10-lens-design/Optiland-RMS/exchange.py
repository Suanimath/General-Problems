from solve import *
def moves(z,I,k=1):
 g=G[I];y=ev(z,g,k)[0]
 J=ev(z,g,k,True); L=[]
 for j in range(18):
  h=g.copy();h.flat[j]+=1e-7
  L.append((ev(z,h,k)[0]-y)*1e7)
 L=np.array(L).T
 # eliminate geometry by ridge least squares
 H=np.column_stack([y,L])
 T=np.linalg.lstsq(np.vstack([J,np.diag([.00008]*12+[.000015]*13)]),np.vstack([H,np.zeros((25,19))]),rcond=1e-10)[0]
 R=H-J@T
 A=R.T@R
 result=[]
 for i in range(6):
  h=G-g[i]
  sl=slice(1+3*i,4+3*i)
  v=A[0,0]+h@(2*A[0,sl])+np.sum((h@A[sl,sl])*h,axis=1)
  v+=np.sum((h@T[:,sl].T)**2,axis=1)*1e-10
  for j in np.argsort(v)[:30]:
   if v[j]>=A[0,0] or np.linalg.norm(h[j])<1e-7:continue
   if any(a[1]==i and np.linalg.norm(G[a[2]]-G[j])<2.e-5 for a in result):continue
   result.append((v[j],i,j,T[:,0]+T[:,sl]@h[j]))
   if sum(a[1]==i for a in result)>=3:break
 return sorted(result,key=lambda t:t[0])
def run(label,src):
 z,I=load(src);z=fit(z,G[I],1,125)
 for it in range(22):
  best=loss(z,G[I]);opt=None
  for v,i,j,p in moves(z,I)[:6]:
   ids=I.copy();ids[i]=j
   trial=z-p
   if loss(trial,G[ids])>8:trial=z
   if loss(trial,G[ids])>1000:continue
   t=fit(trial,G[ids],1,45)
   l=loss(t,G[ids])
   if l<best*.999:best=l;opt=t,ids
  print(label,it,best,flush=True)
  if opt is None:break
  z,I=opt
  save(label,z,I)
 z=fit(z,G[I],2,130)
 save(label,z,I)
if __name__=='__main__':
 run(sys.argv[1],sys.argv[2])
