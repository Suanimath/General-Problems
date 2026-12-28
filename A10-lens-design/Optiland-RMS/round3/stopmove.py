"""Open the pupil and field continuously after moving a stop to a distant face.
SLOT 6 and SLOT 17 in plane mode use a plane stop at the vertex, outside the glass.
"""
from tight import *
import solve
def setup(plane):
 # Generate one module with a dynamic angle factor and both plane-stop branches.
 s=Path('adjoint.cu').read_text().replace('1.006+.015','1.0016+.001')
 s=s.replace('10.006:i%2?.001:2.002','10.0006:i%2?.0002:2.0005').replace('i%2?.01:1.015','i%2?.0003:1.001')
 s=s.replace('-.975','-.992').replace('gap]+.01','gap]+.00005').replace('ttl-79.99','ttl-79.999').replace('-.498','-.4999')
 k=s.index('  y[3*i]=')
 s=s[:k]+s[k:].replace('fmax(0.,','(')
 if plane:
  s=s.replace('double frac=gap<0?.5:', 'double frac=gap<0?(mode==17?0.:.5):')
  s=s.replace('double inv=0,errx=0,erry=0;', '''double inv=0,errx=0,erry=0;
   if(mode==6){face=-1;dx.ts={1.,0.,0.};dy.ts={0.,1.,0.};inv=1.;}
   if(mode==17){face=-1;gap=11;}''')
  s=s.replace(' y[40]=.000001*',' if(mode==6)y[39]=-.01*s[0]; if(mode==17)y[39]=.01*s[11];\n y[40]=.000001*')
 s=s.replace('const int *which,int *bad){','const int *which,int *bad,double magn){')
 s=s.replace('double beta,double efl){','double beta,double efl,double magn){')
 s=s.replace('*.017453292519943295','*magn*.017453292519943295')
 assert s.count('double magn')==2 and s.count('*magn*')==2
 adj.mod=cp.RawModule(code=s,options=('--std=c++17',))

_original=adj.invoke
factor=1.
def scaled(name,n,*args):
 if name in ('rays','center'):args=(*args,np.float64(factor))
 return _original(name,n,*args)
def evaluate_stop(z,i,k=13):
 f=optical(cp.asarray(z),cp.asarray(G[i]),k,False,1.,1.,6)[:,0]
 return cp.sqrt(merit(f,1.)).get()*1000
def run(tag,slots):
 global factor
 adj.invoke=scaled
 anchors='bassarab pmk psk lah52 bsm7 altbasin_1 altpairs_0 rear_1 rear_2 rear_3'.split()
 Z,I=shortlist(anchors+['scan.npz'],612);Z,I=Z[:48],I[:48]
 for plane in (False,True):
  variants=[s for s in slots if not plane or s in (6,17)]
  if not variants:continue
  setup(plane)
  for slot in variants:
   adj.MODE=solve.MODE=slot;solve.grid.cache_clear()
   z=Z.copy()
   if slot<6:z[:,23]=np.linspace(.2,9.8,len(z))
   for a in (.29,.46,.64,.79,.90,1.):
    factor=a;adj.fnum=4.07985/(.16+.84*a)
    stages=[(4,.024,34,3),(6,.16,22,4)] if a<1. else [(4,.016,60,3),(6,.15,50,4),(7,1.,59,4),(13,2.,31,5)]
    initial=evaluate_stop(z,I,4)
    if not np.any(initial<1.e4):
     print('no viable initial branch',plane,slot,a);break
    q=tune(z,I,stages)
    score=evaluate_stop(q,I,k=7 if a<1 else 13)
    valid=np.isfinite(score)&(score<1.e4)
    z=np.where(valid[:,None],q,z)
    print('step',int(plane),slot,a,int(valid.sum()),float(np.nanmin(score)))
    if a==1.:
     np.savez('models/'+tag+'_%02d_%d.npz'%(slot,plane),z=z,I=I,c=score)
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2:])))

