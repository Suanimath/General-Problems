"""Change the physical pupil independently of the d-line joint transfer.

Insert a fictitious canonical matrix and its inverse in the two stop
conjugates and realize both targets as actual refracting curvatures.
All temporary matrices are eliminated before real-ray optimization.
"""
from branch_forms import *
from branch_invariant import instrument,rotated
from optical import prescription
from itertools import product

def drift(t):return np.array([[1.,t],[0.,1.]])
def target(M,m,v):
 # K(v) diag(m,1/m) T(M) controls entrance magnification, chief
 # ray conjugate and marginal angle at the stop independently.
 return np.stack([m,M*m,-v*m,1./m-v*M*m],axis=-1).reshape((-1,2,2))
def restore(p,t,H,j):
 X=channel(p,t,0,j);Y=channel(p,t,j,p.shape[-1]-1)
 cond=(abs(H[:,0,1])>.02)&(abs(X[:,0,1]*Y[:,0,1])>.02)
 p[:,j]=((Y@X)[:,0,1]-H[:,0,1])/(X[:,0,1]*Y[:,0,1])
 core=Y.copy();core[:,:,0]-=Y[:,:,1]*p[:,j,None]
 A=core@X
 p[:,0]=(A[:,0,0]-H[:,0,0])/H[:,0,1]
 p[:,-1]=(A[:,1,1]-H[:,1,1])/H[:,0,1]
 return cond
def starts(src,N,rng):
 cfg=json.loads(Path('models/'+src+'.json').read_text());assert cfg['slot']==4
 z0,i0=load(src);p0,t0=terms(z0,i0)
 L=matrix(p0[:8],t0[:7]);R=matrix(p0[8:],t0[8:])
 a=t0[7]*z0[31]*.1;b=t0[7]-a
 z=np.tile(z0,(N,1));I=np.tile(i0,(N,1))
 stress=rng.uniform(.15,1.,N)
 m=np.exp(stress*rng.uniform(-.38,.42,N))
 s=stress*rng.uniform(-8.,8.,N);v=stress*rng.uniform(-.06,.055,N)
 U=target(s,m,v);inv=np.linalg.inv(U)
 assert np.max(abs(np.linalg.det(U)-1.))<1.e-12
 goalL=drift(-a)@U@drift(a)@L
 goalR=R@drift(b)@inv@drift(-b)
 # Add lens bending and spacing noise before restoring all six
 # matrix degrees. Keep the geometric length and stop central gap.
 z[:,:16]+=np.repeat(rng.standard_normal((N,8))*stress[:,None]*1.35,2,axis=1)
 l=rng.standard_normal(N)*stress*.95
 z[:,17]+=l;z[:,21]-=l
 p,t=terms(z,I);good=np.zeros(N,bool)
 for j in range(6):
  js=slice(j,None,6)
  good[js]=restore(p[js,:8],t[js,:7],goalL[js],1+j)&restore(p[js,8:],t[js,8:],goalR[js],1+(5*j+2)%6)
 z[:,:16]=100.*p*np.tile([1.,-1.],8)/np.repeat(G[I,1]-1.,2,axis=1)
 p,t=terms(z,I);total=matrix(p,t)
 pupil=drift(a)@matrix(p[:,:8],t[:,:7])
 old=matrix(p0,t0)
 defect=np.maximum(abs(total-old).max((1,2)),abs(pupil-U@drift(a)@L).max((1,2)))
 good&=(defect<1.e-9)&(abs(z[:,:16]).max(1)<15.8)&(pupil[:,0,0]>.65)
 # Limit excessively grazing caps before the high-order Snell test.
 r0=np.array(cfg['physical']);x=np.full(N,r0[32]/r0[35]/r0[34]);y=-.5*pupil[:,0,1]/pupil[:,0,0]
 X=np.zeros(N);Y=np.full(N,.5);risk=np.zeros(N)
 for j in range(16):
  risk=np.maximum(risk,.01*abs(z[:,j])*(abs(x)+abs(y)))
  X-=x*p[:,j];Y-=y*p[:,j]
  if j<15:x+=X*t[:,j];y+=Y*t[:,j]
 good&=(risk<1.03)
 pet=np.sum(p/np.repeat(G[I,1],2,axis=1),axis=1)-np.sum(p0/np.repeat(G[i0,1],2))
 chrom=np.zeros(N)
 for w in (0,2):
  chrom+=np.linalg.norm((matrix(*terms(z,I,w))-matrix(*terms(z0,i0,w)))*np.array([[1.,.03],[25.,1.]]),axis=(1,2))
 return z[good],I[good],np.column_stack([s,m,v,risk,pet,chrom,defect,pupil[:,0,0],pupil[:,0,1]])[good],cfg

def rank(trace,z,i,cfg):
 s,j,a=prescription(z,i,4,cfg['efl'],cfg['fno'],False)
 pupil=np.array([[0.,1.],[0.,-1.],[1.,0.],[-1.,0.],[0.,0.]])
 sf=s[:j+1].copy();sf[-1,1]=.02
 q=np.stack([rotated(trace,(sf,j,a),np.array([0.,np.sin(np.deg2rad(t))]),1,pupil)for t in [0,10,20,30]])
 width=np.stack([q[:,0,2,1]-q[:,1,2,1],q[:,2,2,0]-q[:,3,2,0]],axis=-1)
 if width.min()<5.7 or width.max()>7.8:raise ValueError('severe aberration')
 # A slightly displaced conjugate is viable even with some initial
 # focus error. Screen very large downstream aberrations only.
 r=rotated(trace,(s,j,a),np.array([0.,.5]),1,pupil)
 geo=np.linalg.norm(np.std(r[:,0,:],axis=0))
 return width,geo

def generate(src,out,N,seed):
 assert out.startswith('branch_')
 rng=np.random.default_rng(seed);z,i,m,cfg=starts(src,N,rng)
 print('candidate counts',N,len(z),flush=True)
 trace=instrument();ref,_=rank(trace,*load(src),cfg)
 cost=np.array([[1.,1.],[1.09,1.01],[1.31,1.07],[2.11,1.43]])
 rows=[]
 for j in range(len(z)):
  try:w,g=rank(trace,z[j],i[j],cfg)
  except ValueError:continue
  a=np.sqrt(np.sum(((ref/w)**2)*cost)/cost.sum())
  rows.append((j,a,g,*w.ravel()))
 t=np.array(rows);j=t[:,0].astype(int);z=z[j];i=i[j];m=m[j]
 print('traceable',len(z),'relative width loss',np.quantile(t[:,1],[0.,.1,.5,.9,1.]))
 q=t[:,1]+.095*t[:,2]+.50*m[:,5]+1.5*abs(m[:,4])
 # Stratify by initial blur to avoid equating large launch apertures
 # with successful imaging. Compare a matched random control.
 ids=np.argsort(t[:,2]);early=[];control=[]
 for part in np.array_split(ids,8):
  n=min(32,len(part)//2)
  opt=part[np.argsort(q[part])]
  early.extend(opt[:n]);control.extend(rng.permutation(opt[n:])[:n])
 selection=np.r_[early,control].astype(int)
 Y=np.column_stack([m,t[:,1:],q]);check=np.stack([physical(z[k],i[k],4,cfg['efl'],cfg['fno'])for k in selection])
 ref0=np.array(cfg['physical']);err=np.max(abs(check[:,31]-ref0[31]));track=np.max(abs(check[:,16:32].sum(1)-ref0[16:32].sum()))
 assert err<1.e-8 and track<1.e-8
 result=dict(seed=seed,reference=src,total=N,traceable=len(t),selected=len(early),max_error_bfd=err,
      max_error_track=track,max_error_transfer=m[selection,6].max(),estimated_pupil_cost_ratio=[float(t[k,1].mean())for k in (early,control)],
      median_initial_edge_rms=[float(np.median(t[k,2]))for k in (early,control)])
 np.savez('models/'+out+'.npz',z=z[selection],I=i[selection],meta=Y[selection],slot=4,efl=cfg['efl'],fno=cfg['fno'])
 print(result)
 Path('runs/'+out+'_proof.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':generate(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
