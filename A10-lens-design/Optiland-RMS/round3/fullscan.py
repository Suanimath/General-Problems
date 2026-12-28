"""All unique single-catalogue substitutions with ABCD-preserving starting points."""
from lattice import *
if __name__=='__main__':
 z,i=load('models/'+sys.argv[1])
 a=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 J=np.tile(i,(6,len(a),1))
 for l in range(6):J[l,:,l]=a
 J=J.reshape(-1,6)
 Z=transport(np.tile(z,(len(J),1)),G[i],G[J])
 print('spectra',len(a))
 solve_designs(Z,J,sys.argv[2],subset=1152)
