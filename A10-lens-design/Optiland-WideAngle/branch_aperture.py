"""Direction of maximum weighted entrance-pupil expansion for a local loss budget."""
from branch_refine import *
import subprocess,csv

def build():
 src=Path('wave.cpp').read_text()
 prefix='o[4*(M+1)]=opl;o[5*(M+1)]=-.5*att;'
 end='for(int h=0;h<rows;h++)o[(M+1)*h+1+l]=w[h]+a1*launches[0][h]+b1*launches[1][h];'
 assert src.count(prefix)==src.count(end)==1
 src=src.replace(prefix,'o[4*(M+1)]=x;o[5*(M+1)]=y;')
 src=src.replace(end,end+'\n     o[4*(M+1)+1+l]=a1;o[5*(M+1)+1+l]=b1;')
 subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fno-math-errno','-x','c++','-','-o','branch_aperture_tangent.so'],input=src,text=True,check=True)
 so=ct.CDLL('./branch_aperture_tangent.so');so.slope.argtypes=optimize.wave.slope.argtypes
 return so

def launch(so,x,job):
 a=geom(x,job.I,job.slot)
 old=optimize.wave;optimize.wave=so
 try:
  p=np.array([[raw(a.v,job.slot,job.idx[w],job.absorb[w],t,job.nodes[:5],6)for w in range(3)]for t in job.fields])
 finally:optimize.wave=old
 h=convert(p,a)
 return cat([h[:,:,1,5]-h[:,:,2,5],h[:,:,3,4]-h[:,:,4,4]])

def weights(key,N=256):
 args=get(key);s,stop,a=args;E,_,X=para(s,stop)
 sample,mask=pixels(N)
 p=np.vstack([np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float),sample])
 freq=20.
 otf=np.zeros((2,4,3),complex);jac=otf.copy()
 for j,t in enumerate((0,10,20,30)):
  for w in (1,0,2):
   h=beam(s,stop,a,t,w,p)
   if w==1:chief=h[0,:2]
   V=np.zeros((N,N),complex);V[mask]=h[5:,5]*np.exp(2j*np.pi*path(h[5:],h[0],X)/wl[w])
   for d,du in enumerate((h[2,3]-h[1,3],h[4,2]-h[3,2])):
    lag=(N-1)*freq*wl[w]/du;k=int(lag);r=lag-k
    W=V.T if d else V;energy=np.vdot(W,W).real
    C0=np.vdot(W[k:],W[:-k])/energy;C1=np.vdot(W[k+1:],W[:-k-1])/energy
    tau=np.exp(-2j*np.pi*freq*(h[0,1-d]-chief[1-d]))/3.
    otf[d,j,w]=tau*((1.-r)*C0+r*C1)
    jac[d,j,w]=-tau*lag*(C1-C0)
 O=otf.sum(2);M=abs(O)
 alpha=((1.-M)/(4.*M))[:,:,None]*np.real(jac*O.conj()[:,:,None])
 assert alpha.min()>0.
 return np.mean((1.-M)**2),alpha.ravel()
def profile(key,so):
 assert key.startswith('branch_')
 a=np.load('models/'+key+'_8x9_hessian.npz');x=a['x'];i=a['I'];slot=int(a['slot'])
 job=Task(i,slot,gap=.05,margin=.003)
 W=launch(so,x,job)
 rows=list(csv.DictReader(open('runs/'+key+'_invariant.csv')))
 captured=np.array([float(r['launch_width_mm'])for r in rows]).reshape((4,3,2)).transpose(2,0,1).ravel()
 assert np.max(abs(W.v-captured))<1.e-10
 for v in np.random.default_rng(19613).normal(size=(3,len(x))):
  eps=1.e-6
  test=(launch(so,x+v*eps,job).v-launch(so,x-v*eps,job).v)/(2.*eps)
  err=np.linalg.norm(test-W.j@v)/np.linalg.norm(test)
  print('derivative rel error',err);assert err<1.e-6
 score,alpha=weights(key)
 T=a['directions'];L=a['eigenvalues'];assert L.min()>0.
 q=alpha/alpha.sum()
 rows=[];directions=[]
 for j,h in enumerate([q]+[np.eye(24)[k] for k in range(24)]):
  b=(h/W.v)@W.j@T
  gain=np.sum(b*b/L)
  z=T@(b/L)/gain
  assert abs((h/W.v)@W.j@z-1.)<1.e-9
  delta=(W.j@z/W.v).reshape(2,4,3)
  rows.append(dict(component=j,capacity=gain,predicted_cost_0p1pct=.5e-6/gain,
                   normalized_response=delta.tolist(),top_modes=np.argsort(b*b/L)[::-1][:4].tolist(),
                   maximum_scaled_step_0p1pct=.001*abs(z).max()))
  directions.append(z)
 report=dict(source=key,score_256=score,gross_improvement_per_log_width=alpha.sum(),weights=q.reshape(2,4,3).tolist(),
      weighted=rows[0],individual=rows[1:])
 np.savez('models/'+key+'_expansion.npz',x=x,I=i,W=W.v,Wj=W.j,weights=q,directions=np.stack(directions),slot=slot)
 Path('runs/'+key+'_expansion.json').write_text(json.dumps(report,indent=2)+'\n')
 print(key,'score',score,'1permille aperture improvement',alpha.sum()*.001,'predicted on-manifold cost',rows[0]['predicted_cost_0p1pct'],
      'max dy',rows[0]['maximum_scaled_step_0p1pct'],'strong modes',rows[0]['top_modes'],flush=True)
if __name__=='__main__':
 so=build()
 for key in sys.argv[1:]:profile(key,so)
