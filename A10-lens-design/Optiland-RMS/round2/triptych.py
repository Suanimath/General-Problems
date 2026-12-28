"""Tensor geometry over profiled double substitutions. Search all K^6 additive predictions."""
from spectra import *
def candidates(z,I,K,seed):
 rng=np.random.default_rng(seed)
 Q,T,_=profile(z,I,4e-6,.04)
 raw=[];hh=[]
 for l,i in enumerate(I):
  local=h[ok]-h[i]
  new=Q[:,-1]+local@Q[:,3*l:3*l+3].T
  J=np.delete(Q[:,:18],slice(3*l,3*l+3),axis=1)
  P=np.eye(19)-J@np.linalg.solve(J.T@J+np.eye(15)*1.e-9,J.T)
  r=np.linalg.norm(local,axis=1)
  score1=np.sum(new**2,axis=1)
  score2=np.sum((new@P)*new,axis=1)+1.e-9*r**2
  ranks=[np.argsort(x)for x in [score1,score2,r,r+.2*rng.random(len(r))]]
  ids=[i];seen={tuple(h[i].round(6))}
  for j in range(1,K):
   skip=int(rng.uniform(0,j*1.7)) if j>K//2 else 0
   for idx in ranks[(j+3)%4][skip:]:
    v=ok[idx];key=tuple(h[v].round(6))
    if key not in seen:seen.add(key);ids.append(v);break
  raw.append(ids);hh.append((h[ids]-h[i])@Q[:,3*l:3*l+3].T)
 V=np.array(hh);V-=V.mean(1,keepdims=True)
 U=np.linalg.svd(V.reshape(-1,19),full_matrices=False)[2]
 bits=np.log2(1.+np.std(V@U.T,axis=1)/1.e-5)
 prices=[]
 for part in pairs:
  a,b,c=np.sort(np.max(bits[np.asarray(part)],axis=1),axis=0)
  prices.append((.5*a+b).sum())
 return np.array(raw),np.array(prices)
def merge(z,I,part,nout,reg=4.e-6):
 n=len(z)//3
 # At each cut keep every triple in the score contraction; retain the best c per (a,b)
 # and also the best b per (a,c) for downstream nonlinear validation.
 x=pack(norm_z(z,I),I).reshape(3,n,43)
 delta=x-x[:,:1]
 dr=cp.asarray(delta[:,:,:25]*np.array([1.]*12+[.23]*12+[1.])*reg)
 y=optical(cp.asarray(z),cp.asarray(G[I]),4,False,.05,1.,3)[:,0].reshape(3,n,-1)
 y=cp.concatenate((y,dr),axis=2)
 a,b,c=y-(2/3)*y[:,:1]
 ab=cp.sum(a*a,1)[:,None]+cp.sum(b*b,1)[None,:]+2*a@b.T
 ac=2*a@c.T+cp.sum(c*c,1)[None,:];bc=2*b@c.T
 entries=[]
 for start in range(0,n,12):
  pace(cp)
  cost=ab[start:start+12,:,None]+ac[start:start+12,None,:]+bc[None,:,:]
  for axis in (1,2):
   k=cp.argmin(cost,axis=axis)
   e=cp.take_along_axis(cost,cp.expand_dims(k,axis),axis=axis).reshape(-1)
   take=cp.argpartition(e,nout)[:nout];rank=e[take].get()
   l,m=divmod(take.get(),n);ind=k.ravel()[take].get()
   entries.extend(zip(rank,l+start,ind if axis==1 else m,m if axis==1 else ind))
 seen=set();selection=[]
 for e,a,b,c in sorted(entries):
  if (a,b,c) in seen or not np.isfinite(e):continue
  seen.add((a,b,c));selection.append((a,b,c))
  if len(seen)>=nout:break
 if not selection:raise RuntimeError('all pair assignments failed')
 sel=np.array(selection);v=x[0,0]+sum(delta[j,sel[:,j]]for j in range(3))
 J=np.zeros((len(sel),6),int)
 for j,side in enumerate(part):J[:,side]=I.reshape(3,n,6)[j,sel[:,j]][:,side]
 return transport(v[:,:25],np.full_like(G[J],1.65),G[J]),J
def trip(label,tag,K,seed,method):
 z,I=load(label);z=norm_z(z[None],I[None])[0]
 cat,prices=candidates(z,I,K,seed)
 part=pairs[0] if method=='fixed' else pairs[prices.argmin()] if method=='priced' else pairs[int(method)]
 print(tag,K,'triples',K**6,'cut',part,prices[0],prices.min())
 a,i=makebatch(z,I,cat,part)
 bank=[]
 for start in range(0,len(a),480):
  v,c=optimize_gpu(a[start:start+480],i[start:start+480],[(4,.02,35,1.,2),(4,.12,32,1.,2)])
  bank.append(v)
 v=np.vstack(bank)
 Z,J=merge(v,i,part,384)
 Z,c=optimize_gpu(Z,J,[(4,.012,42,1.,2),(6,.09,48,1.,3),(6,.98,41,1.,3)])
 keep(Z,J,tag)
if __name__=='__main__':trip(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
