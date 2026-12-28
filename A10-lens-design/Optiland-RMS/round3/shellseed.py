"""Finite paraxial isomorphisms of elements 4+5, including reversed index order.
Uses rays (height, n*angle). All thicknesses are in the source's internal scale.
No dependence on the optimization CUDA code for the identity checks.
"""
from solve import *
from pathlib import Path
from itertools import product
def matrix(Z,L):
 # Full matrix, in each of the F,d,C lines, across the two thick elements.
 A,B,C,D=1.,0.,0.,1.
 for k in (6,7,8,9):
  n=L[:,k//2]
  p=Z[:,k,None]*.01*(n-1)*(-1)**k
  C=C-p*A;D=D-p*B
  if k!=9:
   h=Z[:,k+12,None]/(1 if k%2 else n)
   A=A+C*h;B=B+D*h
 return np.stack([A,B,C,D],axis=-1)
def invariants(z,i):
 A,B=G[i[3:5],1]
 P=(1.-A)*z[7]*.01;Q=(B-1.)*z[8]*.01
 g=z[19]
 F=P+Q-g*P*Q
 return F,z[18]/A+g*Q/F,z[20]/B+g*P/F
def jump(z,i,J,g):
 F,da,db=invariants(z,i)
 A,B=G[J[:,3],1],G[J[:,4],1]
 Z=np.tile(z,(len(A),1))
 Z[:,:12]*=np.repeat((G[i,1]-1)/(G[J,1]-1),2,axis=1)
 Z[:,12:23:2]*=G[J,1]/G[i,1]
 d=A-B-F*g
 det=d*d+4*F*B*(A-1.)*g
 a=(d+np.copysign(np.sqrt(np.maximum(0.,det)),A-B))/(2*F)
 b=a+g
 P=(A-1)/a;Q=(1.-B)/b
 Z[:,7]=-100/a;Z[:,8]=-100/b
 Z[:,18]=A*(da-g*Q/F);Z[:,19]=g;Z[:,20]=B*(db-g*P/F)
 return Z,(det>=0.)&(np.abs(a)>7.2)&(np.abs(b)>7.2)&(Z[:,18]>2.1)&(Z[:,20]>2.1)
def rankpairs(label='bassarab',tag='shells'):
 z,i=load('models/'+label)
 F,da,db=invariants(z,i)
 x=matrix(z[None],G[i][None])[0]
 print('source',label,'F',F,'Dr',da,db,'M',x,'d det',np.linalg.det(x[1].reshape(2,2)))
 ex=json.load(open('excluded.json'))
 ok=np.array([j for j in range(len(names)) if names[j] not in ex])
 good=ok[np.unique(G[ok].round(10),axis=0,return_index=True)[1]]
 rng=np.random.default_rng(96331)
 S=[];ref=G[i[3:5]];N=ref[:,1]
 s0=np.diff(ref[:,0]-ref[:,2])[0]/np.diff(N)[0]
 u0=np.diff(ref[:,1]-.3*ref[:,0]-.7*ref[:,2])[0]/np.diff(N)[0]
 # Throughput at the sensor: reduced coordinates incident at the front of 4.
 # Match the matrix over the full field, plus the residual color of the contact.
 pet0=np.sum((ref[:,1]-1.)*(z[[6,8]]-z[[7,9]])*.01/ref[:,1])
 norm=np.array([6.,.28,6.*34,.28*34])
 cnt=0;err=0.
 for p in range(0,len(good),44):
  ia,ib=np.meshgrid(good[p:p+44],good,indexing='ij')
  A=G[ia,1];B=G[ib,1];t=A*da+B*db-z[18:21].sum()
  use=(abs(A-B)>.146)&(np.abs(t)<6.8)&(A>1.41)&(B>1.41)&(A<2.05)&(B<2.05)
  J=np.tile(i,(int(use.sum()),1));J[:,3]=ia[use];J[:,4]=ib[use]
  if not len(J):continue
  Z,valid=jump(z,i,J,0.)
  M=matrix(Z,G[J])
  err=max(err,np.max(abs(M[:,1]-x[1])))
  r=(M[:,[0,2]]-x[[0,2]])*norm
  S1=np.linalg.norm(r,axis=(1,2));S2=np.linalg.norm(r[:,0]+r[:,1]*2.33,axis=1)
  A,B=G[J[:,3]],G[J[:,4]]
  d=(B-A);s=(d[:,0]-d[:,2])/d[:,1]
  u=(d[:,1]-.3*d[:,0]-.7*d[:,2])/d[:,1]
  pet=np.sum((G[J[:,3:5],1]-1)*(Z[:,[6,8]]-Z[:,[7,9]])*.01/G[J[:,3:5],1],axis=1)
  vals=np.column_stack([J[:,3:5],d[:,1],S1,S2,t[use],s-s0,u-u0,pet-pet0])
  S.append(vals[valid]);cnt+=valid.sum()
 print('screened',len(good)**2,'candidates',cnt,'max matrix error',err)
 assert err<1.e-10
 S=np.vstack(S)
 picks=[]
 for sign in [1,-1]:
  M=S[S[:,2]*sign>0]
  a,b,t,s,u,c=M[:,3:].T
  rms=((a/.006)**2+(b/.001)**2)**.5
  disp=((s/.003)**2+(u/.00004)**2)**.5
  ttl=np.maximum(0.,t)/1.75+abs(t)/6.
  pet=abs(c)/.0007
  dist=abs(M[:,2]-sign*.207)/.055
  criteria=[rms,disp,rms+.45*disp+.9*ttl+.3*pet,disp+.35*ttl+.85*pet,pet+.25*rms+.7*ttl,disp+.3*dist+.5*ttl+.5*rms]
  idx=np.argsort(np.column_stack(criteria),axis=0)[:1600]
  _,first=np.unique(idx.flatten(),return_index=True)
  sel=idx.flatten()[np.sort(first)][:2680]
  picks.append(M[sel])
  print('branch',sign,'selected',len(sel),'best examples',[(names[int(m[0])],names[int(m[1])])for m in M[sel[:5]]])
 pairs=np.vstack(picks)
 np.savez('models/'+tag+'.npz',pairs=pairs,source=label)
 # Independent matrix equality checks across both curvature signs and finite gaps.
 J=np.tile(i,(len(pairs),1));J[:,3:5]=pairs[:,:2].astype(int)
 for g in (.0009,.02,.08,.20,.35):
  Z,ok=jump(z,i,J,g)
  err=np.max(abs(matrix(Z[ok],G[J[ok]])[:,1]-x[1]))
  cc=np.max(abs(100/Z[ok,7]-100/Z[ok,8]-g))
  print('gap',g,'valid',ok.sum(),'matrix max',err,'concentric error',cc)
  assert err<1.e-10 and cc<1.e-10
if __name__=='__main__':rankpairs(*sys.argv[1:])

