"""Stratified continuation over element order, stop and optical length."""
from first import *
def split(x,i,s):
 return (V[i[:,0]]>V[i[:,1]]).astype(int)+s*2+np.where(x[:,3:6].sum(1)>22.,40,np.where(x[:,3:6].sum(1)<6.,20,0))
def branch(z,i,s,tag,steps=52):
 print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],'starting points',len(z))
 t0=time.time();h=[];n=3072
 for a in range(0,len(z),n):
  ix=slice(a,a+n)
  x,c=optimize(z[ix],i[ix],s[ix],[(12,.035,steps//2),(8,.45,steps//2)],ret=True)
  h.append((x,c));print('pre',a,np.round(np.nanquantile(c,[0,.01,.1,.5]),6),'t',round(time.time()-t0,2))
 z,c=map(np.concatenate,zip(*h));w=split(z,i,s)
 order=np.argsort(c);idx=np.unique(np.r_[order[:768],*[order[w[order]==k][:90]for k in np.unique(w)]])
 print('advance',len(idx));z,i,s=z[idx],i[idx],s[idx]
 x,c=optimize(z,i,s,[(1,.9,44),(9,6.,32)],ret=True,verbose=True)
 w=split(x,i,s);order=np.argsort(c)
 for k in np.unique(w):
  a=order[w[order]==k][0];print('group',k,round(c[a],6),*(names[v]for v in i[a]),'thick',np.round(x[a,3:6]*10,2))
 show(x,i,s,c,tag,keep=len(c))
 print('elapsed',time.time()-t0)
if __name__=='__main__':
 p=np.load('models/'+sys.argv[1]+'.npz');sl=slice(int(sys.argv[3]),int(sys.argv[4]))
 branch(*(p[key][sl]for key in ('z','i','s')),sys.argv[2],int(sys.argv[5]))
