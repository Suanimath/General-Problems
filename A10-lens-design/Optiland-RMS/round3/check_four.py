"""Finite-difference CPU check of the local material model near Bassarab.
Uses 16 fixed-point aim iterations and the separate C++ path. It does not produce
a competing score. The full-resolution score comes from the unmodified judge.
"""
import os
os.environ['SUBLEVEL_BACKEND']='cpu'
import numpy as np
import json,sys
from pathlib import Path
from solve import load,grid,G,names,MODE
import sq
from exact4 import feasible,profile4,settings
assert MODE==11
sq.grid=lambda k:(grid(k)[0],100*MODE+16)
def spectral(g):
 f,d,c=g.T
 return np.column_stack((20./d,50.*(f-c)/(d-1),1350.*(.3*f-d+.7*c)/(d-1)))
def ref(x):
 a,b,h=(x[25:].reshape(6,3)/[20.,50.,1350.]).T
 d=1./a;g=np.column_stack((d+(d-1)*(h+.7*b),d,d+(d-1)*(h-.3*b)))
 z=x[:25].copy()
 z[:12]*=np.repeat(.65/(d-1.),2);z[12:23:2]*=d/1.65
 y,_=sq.signed(np.r_[z,49.501],g,7)
 assert np.linalg.norm(y[:-41])<.003
 y[-41:-5]*=-np.tile([.05,.05,1.],12)
 y[-7]=0.
 y[-5:-1]*=-np.array([.05,.05,.05,.01])
 y[-1]=0.
 return y
def main():
 z,i=load('models/bassarab');g=G[i]
 t=z.copy();t[:12]*=np.repeat((g[:,1]-1.)/.65,2);t[12:23:2]*=1.65/g[:,1]
 X=np.r_[t,spectral(g).ravel()]
 eps=3.e-7
 Y=np.stack([ref(X)]+[(ref(X+s)-ref(X-s))/(2*eps)for s in np.eye(len(X))*eps])
 excluded=json.loads(Path('excluded.json').read_bytes())
 ok=np.array([n for n,name in enumerate(names)if name not in excluded])
 u=ok[np.unique(G[ok].round(10),axis=0,return_index=True)[1]]
 H=spectral(G[u])[None]-X[31:].reshape(4,3)[:,None,:]
 cpu=[]
 for j,cfg in enumerate(settings):
  Q,T=profile4(Y,*cfg,list(range(4)))
  ids,rms,info=feasible(Q,H,.1703,maxrows=150000)
  assert ids is not None and len(ids)
  gp=json.loads(Path('runs/sub1_sublevel.json').read_bytes())[j]
  row=dict(schedule=j,starts=len(ids),first_rms_um=float(rms[0]),first_glass_list=[names[k]for k in u[ids[0]]],gpu_count=gp['count'],gpu_first_rms_um=gp['best'])
  print(row)
  cpu.append(row)
 Path('runs/local_material_check.json').write_text(json.dumps(cpu,indent=2))
if __name__=='__main__':main()

