from project import *
q=np.load('models/branchA.npz')
z,i,s,c=[q[k]for k in ['z','i','s','c']]
w=(V[i[:,0]]>V[i[:,1]]).astype(int)+s*2+np.where(z[:,3:6].sum(1)>22.,40,np.where(z[:,3:6].sum(1)<6.,20,0))
for k in np.unique(w):
 group=np.where(w==k)[0];best=np.inf
 for m in group[:64]:
  u,h,a=measure(z[m],i[m],s[m],3,.001)
  f=u+max(0.,h)*1.e3
  if f<best:idx=m;best=f
 m=idx
 if best>15:continue
 print('pick',k,m,round(best,6),*(names[t] for t in i[m]),'n',np.round(N[i[m]],4),'V',np.round(V[i[m]],2),'t',np.round(z[m,:],3))
 save('anchor%d'%k,z[m],i[m],s[m],k=3,eps=.001)
