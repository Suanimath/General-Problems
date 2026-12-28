"""Conditional material exchange on the common-cap submanifold."""
from branch_contact import *
from scipy.spatial import cKDTree

def extract(tag):
 cfg=json.load(open('models/'+tag+'.json'));z,I=load(tag)
 job=Contact(I,cfg['slot'],cfg['contact_after_element']-1)
 x=np.r_[z,cfg['efl'],cfg['fno']]
 q=np.r_[transfer(z,G[I],np.full((8,3),1.65)),x[33:],coords[I].ravel()]
 ref=job.evaluate(x,4,5)
 y=job.evaluate(q,4,5)
 for a,b in zip(ref,y):
  err=np.max(abs(a.v-b.v))
  print('model identity',err)
  assert err<2.e-7
 for delta in np.random.default_rng(683903).standard_normal((3,24)):
  d=np.r_[np.zeros(35),delta];eps=3.e-6
  p=job.evaluate(q+d*eps,4,5);s=job.evaluate(q-d*eps,4,5)
  for a,b,c in zip(y,p,s):
   num=(b.v-c.v)/(2.*eps)
   err=np.linalg.norm(num-a.j@d)/np.linalg.norm(num)
   print('geometry+dispersion tangent',err)
   assert err<.001
 r,g,M=job.evaluate(q,6,7)
 print('basis score',loss(r),'active',np.where(g.v<1.e-6)[0])
 np.savez('models/'+tag+'_resp.npz',x=q,I=I,r=r.v,rj=r.j,g=g.v,gj=g.j,contact=job.index)

def project(tag,lam):
 d=np.load('models/'+tag+'_resp.npz');j=int(d['contact']);x=d['x'];I=d['I']
 A=d['rj'][:,:33]/np.sqrt(8.);B=np.column_stack([d['rj'][:,35:],d['r']])/np.sqrt(8.)
 ix=d['g']<1.e-6
 P=d['gj'][ix,:33];Q=np.column_stack([d['gj'][ix,35:],d['g'][ix]])
 normal=np.linalg.norm(P,axis=1);P/=normal[:,None];Q/=normal[:,None]
 # Remove gauge and unused duplicate/empty-thickness variables.
 b=2*j+1
 T=np.eye(33)[[np.argmax(abs(x[:16])),b+1,b+16]]
 P=np.vstack([P,T]);Q=np.vstack([Q,np.zeros((len(T),25))])
 U=np.linalg.svd(P,full_matrices=True)[2][np.linalg.matrix_rank(P):].T
 base=np.linalg.lstsq(P,-Q,rcond=None)[0]
 H=np.diag(np.r_[np.ones(16),np.full(16,.27),1.])
 A=np.vstack([A,lam*H]);B=np.vstack([B,np.zeros((33,25))])
 fit=base+U@np.linalg.lstsq(A@U,-(A@base+B),rcond=1.e-12)[0]
 merit=np.linalg.qr(np.vstack([A@fit+B,np.diag([lam*.23]*24+[0.])]),mode='r')
 return merit,fit,x,I,j
if __name__=='__main__':extract(sys.argv[1])
