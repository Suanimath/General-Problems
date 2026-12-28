from project import *
def generate_multi(files,tag,size=3500):
 pairs=allpairs();H=spectral(pairs);banks=[]
 for file in files:
  z,i,s=load(file);h,U,K=linear(z,i,s);c=np.zeros(len(pairs));rev=V[i[0]]>V[i[1]]
  h0=h.reshape(2,3)[::-1].ravel()if rev else h
  for b in range(0,len(H),65536):
   sl=slice(b,b+65536);u=H[sl]-h0
   if rev:u=np.c_[u[:,3:],u[:,:3]]
   v=np.c_[np.ones(len(u)),u]
   c[sl]=((v@K)*v).sum(axis=1)+np.sum((u*np.array([2.2,.85,.15,2.2,.85,.15]))**2,1)**2
  j=np.argpartition(c,size)[:size];ii=pairs[j,::-1]if rev else pairs[j];zz=np.tile(z,(size,1));zz[:,:7]+=(spectral(ii)-h)@U.T
  bank=(zz,ii,np.full(size,s),c[j]);banks.append(bank)
  k=np.argmin(c[j]);print('rank',file,'picked',*(names[t]for t in ii[k]),'prediction',np.sqrt(c[j[k]]))
 z,i,s,c=(np.concatenate(t)for t in zip(*banks))
 np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=c)
if __name__=='__main__':generate_multi(sys.argv[3:],sys.argv[1],int(sys.argv[2]))
