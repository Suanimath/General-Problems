from solve import *
U=np.array([[0,12,0],[80,0,-80],[900,-3000,2100]])
if __name__=='__main__':
 z,I=load(sys.argv[1] if len(sys.argv)>1 else 'best')
 y,a=ev(z,G[I],14)
 u=y[:-41].reshape(5,-1)[:,:-1].reshape(5,3,-1)*np.sqrt(15)*1000
 mean=u.mean(1,keepdims=True)
 print('mode',MODE,'spot',np.linalg.norm(u.reshape(5,-1),axis=1)/np.sqrt(3))
 print('shared, color, total um',np.sqrt(np.mean(np.sum(mean**2,axis=2))),np.sqrt(np.mean(np.sum((u-mean)**2,axis=2))),np.sqrt(np.mean(np.sum(u**2,axis=2))))
 print('dim',a.round(5))
 print('grids',np.round([loss(z,G[I],k)for k in [4,5,6,3,8,14]],6))
 print('min,PdC,max')
 f,d,c=G.T;P=(d-c)/(f-c)
 for j in np.r_[P.argsort()[:4],P.argsort()[-7:]]:
  print(names[j],round(d[j],4),round((d[j]-1)/(f[j]-c[j]),2),round(P[j],5))
 if len(sys.argv)<2:
  dat=np.load('models/bc.npz');q=dat['x'][dat['c'].argmin()]
  g=q[25:].reshape(6,3)@np.linalg.inv(U.T)
  print('basin',loss(q[:25],g,3),'z',q[:25].round(2))
  print(np.column_stack((g[:,1],(g[:,1]-1)/(g[:,0]-g[:,2]),(g[:,1]-g[:,2])/(g[:,0]-g[:,2]))).round(5))
