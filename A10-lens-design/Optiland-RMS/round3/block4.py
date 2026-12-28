"""Solve the four-glass linearized subproblem using two conditional pairing bounds.
The lower bounds apply only to the regularized local ray model, in floating point.
All real designs that survive this stage require nonlinear reevaluation.
"""
import os
if os.environ.get('SUBLEVEL_BACKEND')=='cpu':
 # Only the small unaccelerated checker imports this path. No CUDA initialization.
 import numpy as np
 cp=np
 def pace(_):pass
else:
 from sweep3 import *
from scipy.linalg import null_space
from pathlib import Path
import csv
def anchors(roots):
 out=[]
 for src in ('bassarab','psk','pmk','altpairs_0','rear_1','altbasin_1'):
  z,i=load('models/'+src);out.append((pack(z[None],i[None])[0],i,src))
 for label,k in [('hullroot',roots),('treeB_d0',roots//2),('treeB_d1',roots//2)]:
  p=np.load('models/'+label+'.npz')
  seen=set();count=0
  for j in p['c'].argsort():
   key=tuple(p['I'][j,:2])
   if key in seen:continue
   seen.add(key)
   out.append((p['x'][j],p['I'][j],label+str(j)))
   count+=1
   if count>=k:break
 return list(map(np.stack,zip(*out)))
def profile4(y,pg,pm,wt,perm):
 w=y.copy()
 # Inactive inequalities are not used for ordering. Active ones give a quadratic
 # tangent penalty. All physical constraints are reintroduced by sweep().
 u=w[:,-41:-1];mask=u[0]>-.00020
 u[0]=np.maximum(0.,u[0]);u*=wt*mask;w[:,-1]=0.
 A=w[1:26].T;B=np.column_stack((w[32:44].T,w[0]))
 W=np.diag(np.r_[[1.]*12,[.25]*12,[1.]])*pg
 reg=np.vstack((A,W))
 T=np.linalg.lstsq(reg,-np.vstack((B,np.zeros((25,13)))),rcond=1.e-14)[0]
 R=np.vstack((B+A@T,W@T,pm*np.eye(12,13)))*1.e3
 ix=np.r_[np.arange(12).reshape(4,3)[perm].ravel(),12]
 Q=np.linalg.qr(R[:,ix],mode='r')
 return Q,T
def distances(A,B):
 A=cp.asarray(A);B=cp.asarray(B)
 result=(2*A)@B.T
 result+=cp.sum(A*A,axis=1)[:,None];result+=cp.sum(B*B,axis=1)[None,:]
 return result
def shortlist2(Q,H,side,cap):
 # Remove the entire image of the other two glasses. No discrete choice can
 # have a lower cost than the unrestricted continuous least-squares choice.
 s=6*side;t=6-s
 N=null_space(Q[:,t:t+6].T)
 M=N.T@Q
 L,R=H[2*side:2*side+2]
 a=L@M[:,s:s+3].T+M[:,-1];b=R@M[:,s+3:s+6].T
 pace(cp);cost=distances(a,b).ravel()
 m=cp.argpartition(cost,cap)[:cap+1]
 p=m[cp.argsort(cost[m])].get();lower=cost[p].get()
 idx=np.stack(np.divmod(p[:-1],len(R)),axis=1)
 vec=np.column_stack((L[idx[:,0]],R[idx[:,1]]))
 chk=np.linalg.norm(vec@M[:,s:s+6].T+M[:,-1],axis=1)**2
 assert abs(chk-lower[:-1]).max()<2.e-7
 return idx,vec,float(lower[-1])
def match4(Q,H,cap,want):
 l,x,e=shortlist2(Q,H,0,cap);r,y,f=shortlist2(Q,H,1,cap)
 # Exact distances inside the retained pair product, one offset only.
 pace(cp);C=distances(x@Q[:,:6].T+Q[:,-1],y@Q[:,6:12].T).ravel()
 ii=cp.argpartition(C,want)[:want]
 q=ii[cp.argsort(C[ii])].get()
 m,n=np.divmod(q,cap)
 vec=np.column_stack((x[m],y[n],np.ones(want)))
 exact=(vec@Q.T);ss=np.sum(exact*exact,axis=1)
 assert abs(ss-C[q].get()).max()<1.e-7
 lower=min(e,f)
 num=int(np.sum(ss<lower-1.e-8))
 return np.column_stack((l[m],r[n])),np.sqrt(ss),np.sqrt(max(0.,lower)),num
def choices(x,i,y,perm,config,unique_ids,cap,want):
 Q,T=profile4(y,*config,perm)
 H=h[unique_ids][None]-x[31:].reshape(4,3)[perm,None,:]
 idx,score,lb,num=match4(Q,H,cap,want)
 J=np.tile(i,(want,1));J[:,2:]=unique_ids[idx[:,np.argsort(perm)]]
 dh=np.column_stack((h[J[:,2:]].reshape(-1,12)-x[31:],np.ones(want)))
 delta=dh@T.T
 step=np.max(abs(delta)*np.r_[[1.]*12,[.35]*12,[1.]],axis=1)
 size=np.minimum(1.,1.35/np.maximum(step,1.e-12))
 Z=transport(x[:25]+delta*size[:,None],np.full_like(G[J],1.65),G[J])
 return Z,J,score,lb,num
def run(tag,nroots,cap,want,budget):
 X,I,labels=anchors(nroots);u=unique();print('anchors',len(X),'catalog',len(u),'pair limit',cap)
 data=[];stats0=[]
 for start in range(0,len(X),18):
  sl=slice(start,start+18);x=cp.ascontiguousarray(cp.asarray(X[sl]))
  pace(cp);gy=optical(x,cp.zeros(1),7,True,1.,1.,4).get()
  for j,Y in enumerate(gy,start):
   if np.linalg.norm(Y[0,:-41])>.003:continue
   for l,cfg in enumerate([(1.5e-6,7.e-6,.021),(4.e-6,3.e-5,.050),(9.e-6,1.2e-4,.075)]):
    perm=[1,2,0,3] if l!=1 else [1,3,0,2]
    z,ids,score,lb,num=choices(X[j],I[j],Y,perm,cfg,u,cap,want)
    data.append((z,ids,score,np.full(want,j),np.full(want,l)))
    stats0.append([labels[j],l,score[0],score[-1],lb,num])
    if j<3 or (j%6==0 and l==0):print('basis',*stats0[-1])
 with open('runs/'+tag+'_model.csv','w',newline='')as fd:
  w=csv.writer(fd);w.writerow(['anchor','schedule','best_um','last_um','omitted_lb_um','below_omitted_lb']);w.writerows(stats0)
 Z,J,c,a,f=map(np.concatenate,zip(*data))
 seen=set()
 for key in ['qt','combine','tricolor','meet','scan','treeA','treeB','shellair']:
  file=Path('models/'+key+'_ranks.npz')
  if file.exists():seen.update(map(tuple,np.load(file)['I']))
 out=[];cnt={};defer=[]
 for j in c.argsort():
  row=tuple(J[j])
  if row in seen:continue
  seen.add(row)
  key=a[j],f[j];cnt[key]=cnt.get(key,0)+1
  if cnt[key]>max(16,budget//len(data)):defer.append(j)
  else:out.append(j)
 sel=np.array((out+defer)[:budget],dtype=int)
 print('models',len(stats0),'resolved first',sum(d[-1]>0 for d in stats0),'new designs',len(sel),'best raw',c[sel].min())
 np.savez('models/'+tag+'_raw.npz',z=Z[sel],I=J[sel],pred=c[sel],anchors=a[sel],schedule=f[sel])
 sweep(Z[sel],J[sel],tag,min(len(sel),1296))
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))

