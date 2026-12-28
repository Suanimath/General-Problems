"""Introduce Rubin-grey in a three-front-element topology.

Each one-lens replacement retains the exact thick-lens d-line power
for the assigned new bending and reduced thickness.  With the
center glass changed, neither chromatic power nor track is assumed
constant.  Focal length is restored by the standard system scale.
"""
from branch_refine import *
def replace(z,i,j,material,bending=1.,tmode=0):
 n=G[i[j],1];m=G[material,1];k=2*j
 z=z.copy();I=i.copy();I[j]=material
 a=z[k]*(n-1.)*.01;b=z[k+1]*(1.-n)*.01
 d=z[16+k]/n;P=a+b-d*a*b
 if tmode==1:d=z[16+k]/m
 if tmode==2:d=z[16+k]*1.40/m
 if not bending:
  v=b;u=(P-v)/(1.-d*v)
 elif j<3:
  v=z[k+1]*(1.-m)*.01*bending
  u=(P-v)/(1.-d*v)
 else:
  u=z[k]*(m-1.)*.01*bending
  v=(P-u)/(1.-d*u)
 z[k]=100.*u/(m-1.);z[k+1]=100.*v/(1.-m);z[16+k]=d*m
 assert abs(u+v-d*u*v-P)<1.e-12
 return z,I

def generate(src,key):
 assert key.startswith('branch_')
 cfg=json.loads(Path('models/'+src+'.json').read_text());slot=cfg['slot'];assert slot==3
 z,i=load(src);k=names.index('MISC:Rubin-grey')
 print('source',src,'n',G[i,1],'new',G[k],flush=True)
 out=[]
 for j in range(8):
  for m,(bend,tmode)in enumerate([(1.,1),(.96,1),(1.04,1),(.88,2),(0.,0),(1.,0),(.80,1),(1.09,2)]):
   u,J=replace(z,i,j,k,bend,tmode)
   try:
    job=Task(J,3,fields=(0,10,20,30),gap=.05,margin=.003)
    job.stop_clearance=.02;job.extras=(26.,27.,28.,29.)
    x=np.r_[u,cfg['efl'],cfg['fno']]
    optimize.otf=geo
    try:r,g,M=job.evaluate(x,4,4)
    finally:optimize.otf=otf
    cost=polish.loss(r)+np.sum(np.minimum(0.,g.v)**2)
   except (ValueError,ArithmeticError):
    cost=np.inf
   out.append((u,J,[j,m,bend,tmode,cost]))
  rows=sorted(out[-8:],key=lambda t:t[2][-1])
  valid=[t for t in rows if np.isfinite(t[2][-1])]
  print('replacement',j+1,'valid',len(valid),'best',rows[0][2])
  for h,t in enumerate(valid[:2]):
   save(key+'_'+str(j+1)+'_'+str(h),t[0],t[1],3,cfg['efl'],cfg['fno'],metadata=t[2])
 z,i,m=map(np.stack,zip(*out))
 np.savez('models/'+key+'.npz',z=z,I=i,meta=m,slot=3,efl=cfg['efl'],fno=cfg['fno'])
if __name__=='__main__':
 for spec in sys.argv[1:]:generate(*spec.split(','))
