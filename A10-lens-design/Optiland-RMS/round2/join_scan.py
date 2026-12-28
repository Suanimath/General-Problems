"""Discrete sweep for the cemented lens. Keep the common d-line surface power."""
from joined import *
def transport_join(z,i,J):
 Z=transport(np.tile(z,(len(J),1)),G[i],G[J])
 den=G[J[:,4],1]-G[J[:,3],1]
 fac=np.divide(G[i[4],1]-G[i[3],1],den,out=np.ones(len(J)),where=abs(den)>.04)
 Z[:,7]=Z[:,8]=z[7]*np.clip(fac,.87,1.10)
 return Z
if __name__=='__main__':
 z,i=load('models/'+sys.argv[1])
 a=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 J=np.tile(i,(6,len(a),1))
 for l in range(6):J[l,:,l]=a
 J=J.reshape(-1,6)
 Z=transport_join(z,i,J)
 solve(Z,J,sys.argv[2],.05,.002,4.0796)
