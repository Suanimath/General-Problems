"""Matched GPU budget. See PAIRED_PLAN.md. Selection uses proxy, not the reported score."""
from tight import *
from transfer import nbr
import csv
def run():
 assert MODE==11
 seed=20261227
 rng=np.random.default_rng(seed)
 files='tq11 apr lat11 recall11 front full lcfull split'.split()
 z=[];i=[];labels=[];seen=set()
 for name in files:
  d=np.load('models/'+name+'.npz')
  n=0
  for j in np.argsort(d['c']):
   key=tuple(G[d['I'][j]].ravel().round(7))
   if key in seen or not np.isfinite(d['c'][j]):continue
   seen.add(key);z.append(d['z'][j]);i.append(d['I'][j]);labels.append(name+'_'+str(j))
   n+=1
   if n==3:break
  assert n==3,(name,n)
 Z=np.repeat(np.stack(z),64,axis=0);I=np.repeat(np.stack(i),64,axis=0);J=I.copy()
 for l in range(len(J)):
  slots=rng.choice(6,rng.integers(1,4),replace=False)
  for k in slots:
   arr=(near if rng.random()<.5 else nbr)[I[l,k],:96]
   arr=arr[np.max(abs(G[arr]-G[I[l,k]]),axis=1)>1.e-7]
   J[l,k]=arr[int(len(arr)*rng.random()**2)]
 t=transport(Z,G[I],G[J])
 p=Z.copy();p[:,:12]=t[:,:12]
 arms=np.stack([Z,p,t],axis=1);ident=np.repeat(J,3,axis=0);flat=arms.reshape(-1,25)
 schedule=[(4,.012,24,2),(6,.10,26,3),(7,.95,30,3)]
 scores=np.full((3,len(flat)),np.inf);out=np.empty_like(flat)
 t0=time.monotonic()
 for n in range(0,len(flat),384):
  batch=n+rng.permutation(384)
  x=flat[batch];g=ident[batch]
  for l,stage in enumerate(schedule):
   x=tune(x,g,[stage])
   f=optical(cp.asarray(x),cp.asarray(G[g]),13,False,1.,1.,4)[:,0]
   err=cp.sqrt(merit(f,.1)).get()*1000
   scores[l,batch]=np.where((err<1e4)&np.isfinite(err),err,np.inf)
  out[batch]=x
  print(n+384,'of',len(flat),'wall',round(time.monotonic()-t0,2))
 sc=scores.reshape(3,24,64,3)
 np.savez('models/paired.npz',arms=arms,z=out.reshape(-1,3,25),I=I,J=J,score=sc,labels=labels,schedule=schedule)
 with open('runs/paired_summary.csv','w')as f:
  w=csv.writer(f)
  w.writerow(['steps','seed_lens','direct_median','power_median','ABCD_median','direct_below_025','power_below_025','ABCD_below_025'])
  for steps,u in zip([24,50,80],sc):
   med=np.median(u,axis=1)
   hit=(u<.25).mean(axis=1)
   for s,v,hits in zip(labels,med,hit):w.writerow([steps,s,*v,*hits])
   print('step',steps,'median of medians',np.median(med,axis=0),'under .25',hit.mean(axis=0),'invalid',np.isinf(u).sum((0,1)))
   for t in (1,2):
    ratio=med[:,t]/med[:,0]
    boot=np.median(ratio[rng.integers(24,size=(20000,24))],axis=1)
    print('arm',t,'median ratio',np.median(ratio),'win',sum(ratio<1),'ties',sum(ratio==1),'bootstrap',np.quantile(boot,[.025,.975]))
 for k,name in enumerate(['direct','power','invariant']):
  j=int(np.argmin(scores[-1,k::3]))
  print(name,'index',j,scores[-1,3*j+k])
  save_sq('models/ab_'+name,np.r_[out[3*j+k],49.501],J[j])
if __name__=='__main__':run()
