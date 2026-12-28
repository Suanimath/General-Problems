from fast import *
def anneal(tag,labels,N,seed):
 rng=np.random.default_rng(seed)
 xs=[];ff=[]
 for l in labels:
  p=np.load('models/'+l+'.npz')
  jj=p['c'].argsort()[np.floor((np.arange(N)/N)**1.6*min(60,len(p['c']))).astype(int)]
  x=p['x'][jj].copy();fix=p['fixed'][jj].copy()
  # Staggered fixation. Keep exact catalog points at easy positions.
  val=x[:,25:].reshape(-1,6,3)
  d,i=cKDTree(h[ok]).query(val)
  take=rng.uniform(size=i.shape)<np.exp(-d/.08)*rng.uniform(0.,1.,(N,1))
  take[::4]=False;take&=~fix
  val[take]=h[ok[i[take]]];fix|=take
  xs.append(x);ff.append(fix)
 x=np.vstack(xs);fix=np.vstack(ff)
 # Marginalize glass identities with progressively narrower Gaussian kernels.
 stages=[(4,.025,54,1.,2,.003,.00028,.12),(4,.035,47,1.,2,.003,.00062,.065),(4,.06,45,1.,2,.003,.0011,.033),(6,.1,48,1.,2,.004,.0035,.009)]
 t,c=optimize_gpu(x,None,stages,fix=fix,verbose=True)
 z,I=snap(t)
 z,v=optimize_gpu(z,I,[(4,.019,64,1.,2),(6,.11,60,1.,2),(6,.95,45,1.,3)])
 keep(z,I,tag)
if __name__=='__main__':anneal(sys.argv[1],sys.argv[3:],int(sys.argv[2]),40611+MODE)
