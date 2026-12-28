from gpu import *
def random(n,seed):
 rng=np.random.default_rng(seed)
 ii=unique[rng.integers(0,len(unique),(n*5,2))];v=V[ii];ii=ii[(np.abs(v[:,0]-v[:,1])>11)&(np.minimum(v[:,0],v[:,1])>22)][:n]
 n=len(ii)
 p=V[ii[:,0]]/(V[ii[:,0]]-V[ii[:,1]])
 power=np.c_[p,1.-p]/(N[ii]-1.)
 # The two bends are weakly correlated through their relative surface curvature.
 alpha=np.where(p>0,.45,.68)+rng.normal(size=n)*.22
 c0=alpha*power[:,0];c1=c0-power[:,0]
 c2=c1+rng.normal(size=n)*.55
 t0=rng.uniform(2.1,7.,n);gap=rng.uniform(.1,1.,n);t1=rng.uniform(2.1,7.,n)
 s=rng.choice([0,1,2,3,4],n,p=[.33,.2,.16,.2,.11])
 z=np.column_stack((c0,c1,c2,t0*.1,gap*.1,t1*.1,np.zeros(n),rng.uniform(.1,.9,n),rng.uniform(-.5,.5,n)))
 return z,ii,s
def show(z,i,s,c,tag,n=6,keep=1500,eps=.001):
 j=np.argsort(c)[:keep]
 np.savez('models/'+tag+'.npz',z=z[j],i=i[j],s=s[j],c=c[j])
 for k,m in enumerate(j[:n]):
  v,r,a=measure(z[m],i[m],s[m],2,eps);tag2=tag+'_%d'%k
  print(tag2,'approx',c[m],'fine',v,'viol',r,'slot',s[m],*(names[t]for t in i[m]),'x',np.round(z[m],6))
  save(tag2,z[m],i[m],s[m],k=3,eps=eps)
def search(Z,I,S,tag,n=1024):
 print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'],'starts',len(Z))
 records=[];t0=time.time()
 for a in range(0,len(Z),n):
  idx=slice(a,a+n)
  x,c=optimize(Z[idx],I[idx],S[idx],[(12,.06,22),(8,.32,18)],verbose=a==0,ret=True)
  print('coarse',a,np.round(np.nanquantile(c,[0,.01,.1,.5]),6),round(time.time()-t0,1))
  records.append((x,c))
 z,c=map(np.concatenate,zip(*records));j=np.argsort(c)[:768];i=I[j];s=S[j]
 x,c=optimize(z[j],i,s,[(1,.5,28),(9,4.,25)],verbose=True,ret=True)
 show(x,i,s,c,tag)
 print('elapsed',time.time()-t0)
if __name__=='__main__':test();search(*random(int(sys.argv[1]),int(sys.argv[2])),sys.argv[3])
