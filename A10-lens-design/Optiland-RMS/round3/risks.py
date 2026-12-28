"""First-order physical sensitivity in a cemented four-five pair.
Take radial and distance derivatives BEFORE EFL/scale normalization.
All catalog choices, the sensor and the physical stop remain fixed during a perturbation.
"""
from spacing import *
from scipy.optimize import minimize
from functools import lru_cache
def raw(Z,idx,k):
 B=len(Z);g=cp.asarray(np.tile(G[idx],(B,1,1)))
 z=cp.ascontiguousarray(cp.asarray(Z))
 nodes=cp.asarray(grid(k)[0]);N=len(nodes)
 R=2;count=N*15;M=count*2+12;D=45
 S=cp.empty((B,R,47));bad=cp.zeros(B,cp.int32);dummy=cp.zeros(1)
 Y=cp.zeros((B,D,M));rad=cp.zeros((B,12,count))
 adj.invoke('prepare',B*R,z,g,MODE,B,25,R,S,dummy,bad,adj.efl,adj.fnum)
 adj.invoke('rays',B*count,S,nodes,B,R,N,MODE,4,0,Y,rad,bad,bad)
 vals=cp.empty((B,D,N*30+46))
 Y[:,0,-12:]=cp.max(rad,axis=2)
 adj.invoke('center',B*D*5,Y,vals,nodes,B,D,N,bad,1.,adj.efl)
 out=cp.ascontiguousarray(vals[:,0])
 adj.invoke('mech',B,cp.ascontiguousarray(S[:,0]),cp.ascontiguousarray(Y[:,0]),out,B,1,N,MODE,bad,1.)
 nominal=cp.sum(vals[:,0,:-41]**2,axis=1)*1e6
 # Columns 1..12 are curvature, 13..24 are separations. The coincident
 # curvature is ONE parameter. The fictitious zero-thickness layer is fixed.
 vals[:,8,:-41]+=vals[:,9,:-41];vals[:,9,:-41]=0.
 # A +delta spacing change advances all remaining faces by delta.
 # Subtract the sensor-distance derivative to keep the sensor fixed in space,
 # exactly as in physical_check.py. The last column remains pure defocus.
 vals[:,13:24,:-41]-=vals[:,24:25,:-41]
 vals[:,20,:-41]=0.
 slope=cp.sum(vals[:,1:25,:-41]**2,axis=2)
 slope[:,:12]*=S[:,0,:12]**2*1.e-4
 # 10 ppm radii, 1 um axial placement. Sensor shift is kept separate.
 slack=-out[:,-41:-1]
 c=cp.hstack([nominal[:,None],slope,slack])
 c[bad!=0,:25]=10.
 return c.get()
def optimize(key,tag,limit,mode):
 assert mode in ('total','peak','expect')
 m=json.load(open('models/'+key+'.json'))
 assert m['cement'] and MODE==11
 set_gap(m['gap'],m['reserve'],True,m['fno'])
 z,i=load('models/'+key)
 use=np.delete(np.arange(25),[0,8,19,23])
 scale=np.r_[[1.]*12,[2.5]*11,1.,.5][use]
 def expand(v):
  x=np.tile(z,(len(v),1));x[:,use]+=v*scale
  x[:,8]=x[:,7];x[:,19]=0.;return x
 def analyze(x,k):
  raw0=raw(x,i,k)
  margin=raw0[:,25:].copy()
  cost=raw0[:,1:24]
  rms2=raw0[:,0]
  # Do not include stop-fraction/paired zero constraints for coincident interfaces.
  valid=np.delete(margin,[21,22,36,37,39],axis=1)
  weights=np.ones(23)
  if mode=='peak':weights[18]=10.
  value=cost@weights
  if mode=='expect':value+=rms2
  return np.column_stack((value,(limit**2-rms2)*10.,valid*10.))
 v0=np.zeros(len(use));start=raw(expand(v0[None]),i,13)[0]
 print('start',key,round(start[0]**.5,9),'variance',start[1:24].sum(),'largest',start[1:24].argmax(),start[1:24].max())
 for k,steps in [(7,105),(13,80),(8,55)]:
  h=1.5e-6
  @lru_cache(maxsize=6)
  def vals(b,grad):
   v=np.frombuffer(b,dtype=np.float64)
   pace(cp)
   if not grad:return analyze(expand(v[None]),k)[0]
   W=np.eye(len(v))*h
   u=analyze(expand(np.vstack([v+W,v-W])),k)
   return ((u[:len(v)]-u[len(v):])/(2*h)).T
  fun=lambda v:vals(v.tobytes(),False)
  grad=lambda v:vals(v.tobytes(),True)
  res=minimize(lambda v:fun(v)[0],v0,jac=lambda v:grad(v)[0],method='SLSQP',bounds=[(-.58,.58)]*len(use),constraints=[dict(type='ineq',fun=lambda v:fun(v)[1:],jac=lambda v:grad(v)[1:])],options=dict(maxiter=steps,ftol=2e-12))
  v=res.x
  detail=raw(expand(v[None]),i,8)[0]
  print(tag,k,res.message,res.nit,'RMS',detail[0]**.5,'worst',detail[1:24].max(),'sum',detail[1:24].sum(),'slack',detail[25:].min(),'target',limit)
  if detail[0]<(limit+.005)**2 and detail[25:].min()>-1e-5:v0=v
 final=expand(v0[None])
 d=raw(final,i,14)[0]
 print('final',tag,d[0]**.5,d[25:].min(),'variance',d[1:24].sum(),'largest',d[1:24].argmax(),d[1:24].max())
 assert d[0]**.5<limit+.00002 and d[25:].min()>-1e-7
 m.update(z=final[0].tolist(),efl=float(adj.efl),proxy_um=float(np.sqrt(d[0])),margin=float(d[25:].min()),grid=14,rim_scale=1.00122,rim_extra=.0003)
 json.dump(m,open('models/'+tag+'.json','w'))
 json.dump(dict(source=key,method=mode,limit_um=limit,variance_diagonal_um2=d[1:25].tolist(),source_variance_diagonal_um2=start[1:25].tolist()),open('runs/risk_'+tag+'.json','w'),indent=2)
if __name__=='__main__':optimize(sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4])

