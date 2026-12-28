from evolve import *
rng=np.random.default_rng(1319)
p=np.load('dense.npz')
H=G@U.T
def project(x,B):
 z=x[:25];q=x[25:].reshape(6,3);g=q@np.linalg.inv(U.T)
 y=ev(z,g,4)[0];A=ev(z,g,4,True)
 C=np.column_stack([(ev(z,g+e.reshape(6,3)*1e-7,4)[0]-y)*1e7 for e in np.eye(18)])
 D=np.column_stack((C,y))
 D[-41:]*=.02; A[-41:]*=.02
 W=np.diag([1.]*12+[.18]*12+[1.])
 T=-np.linalg.solve(A.T@A+2e-10*W,A.T@D)
 R=np.vstack((D+A@T,np.sqrt(2e-10)*np.sqrt(W)@T))
 Q=np.linalg.qr(R,mode='r')
 nearest=ok[cKDTree(H[ok]).query(q,k=65)[1]]
 ids=nearest[np.arange(6),(rng.random((80000,6))**3*65).astype(int)]
 ids=np.unique(ids,axis=0)
 delta=np.column_stack(((G[ids]-g).reshape(len(ids),18),np.ones(len(ids))))
 pred=np.linalg.norm(delta@Q.T,axis=1)
 idx=np.argsort(pred)[:B]
 dz=delta[idx]@T.T
 zz=z+dz*np.minimum(.6,1/np.maximum(.01,np.abs(dz).max(axis=1)))[:,None]
 zz[::2]=z
 return zz,ids[idx]
if __name__=="__main__":
 bank=[project(p['x'][j],64) for j in p['c'].argsort()[:12]]
 z,I=map(np.vstack,zip(*bank))
 z,c=optimize(z,I,[(5,.007,72),(4,.06,60),(2,.9,60)])
 np.savez('project.npz',z=z,I=I,c=c)
 for j in c.argsort()[:5]:
  save('proj'+str(j),z[j],I[j],3)
  print(j,c[j],loss(z[j],G[I[j]],3))
