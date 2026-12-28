from evolve import *
rng=np.random.default_rng(4722)
def rank(z,I,c):
 seen=set(); elite=[]
 for j in np.argsort(c):
  if c[j]>1.2 or not np.isfinite(c[j]):continue
  tag=tuple(I[j])
  if tag not in seen:
   seen.add(tag);elite.append((loss(z[j],G[I[j]],3),j))
 idx=[j for v,j in sorted(elite)[:32]]
 return z[idx],I[idx],np.array([v for v,j in sorted(elite)[:32]])
def league(files,label,ng):
 p=[np.load(t+'.npz') for t in files]
 a,b,c=rank(*(np.concatenate([d[k] for d in p]) for k in ['z','I','c']))
 for t in range(ng):
  js=(rng.random(512)**2*len(c)).astype(int)
  z=a[js].copy();I=b[js].copy()
  for j in range(len(z)):
   if rng.random()<.24:
    mask=rng.random(6)<.5;I[j,mask]=b[rng.integers(len(c)),mask]
   for l in range(rng.choice([1,1,2,2,3])):
    k=rng.integers(6);I[j,k]=near[I[j,k],rng.integers(1,rng.choice([9,40,120]))]
   if j%2:z[j,:12]*=np.repeat((G[b[js[j]],1]-1)/(G[I[j],1]-1),2)
  x,v=optimize(z,I,[(5,.012,42),(4,.12,32),(4,1.,24)])
  a,b,c=rank(np.vstack((a,x)),np.vstack((b,I)),np.r_[c,v])
  np.savez(label+'.npz',z=a,I=b,c=c)
  save(label+str(t),a[0],b[0],3);print(t,c[0],c[-1],flush=True)
if __name__=='__main__': league(sys.argv[3:],sys.argv[1],int(sys.argv[2]))
