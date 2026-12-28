"""Marginal-ray OTF bandwidth term coupled to a low-aberration expansion."""
from sqp import *
import gpu,sqp
def compile_kernel():
 code=Path('wide.cu').read_text()
 code=code.replace('u={0,0,0};','u={channel==3?1.:0.,channel==4?1.:0.,0.};')
 code=code.replace('M=count*2+16','M=count*2+52').replace('M=N*24+16,W=N*24+57','M=N*24+52,W=N*24+65').replace('M=24*N+16,W=24*N+57','M=24*N+52,W=24*N+65')
 code=code.replace('radii?2*count+surf:2*rid','radii?2*count+36+surf:2*rid')
 marker='  for(int ch=0;ch<(radii?1:2);ch++){'
 assert marker in code
 code=code.replace(marker,'''  if(!radii && pupil>=N-3){
   bool sag=(pupil==N-1);
   double a=sag?dx.v.x:dx.v.y,b0=sag?dy.v.x:dy.v.y;
   V stopgrad={(dx.ts.y*b0-dy.ts.y*a)*inv,(dy.ts.x*a-dx.ts.x*b0)*inv,0.};
   double *loc=Y+b*(R>1?59:1)*M+2*count+3*(rid/N)+pupil-(N-3);
   loc[0]=(sag?v.x:v.y)-stopgrad.x*errx-stopgrad.y*erry;
   if(R>1)back(steps,inc,s,wave,face,gap,stopgrad,px,py,sag?3:4,surf,loc,M);
  }
'''+marker)
 marker='  for(int i=0;i<=N*6;i++)y[i]=k?0:10.;'
 code=code.replace(marker,marker+'\n  Y[l*W+24*N+4+f*2]=Y[l*W+24*N+5+f*2]=k?0:10.;')
 code=code.replace(' y[N*6]=0.;',''' y[N*6]=0.;
 const double *base=X+(l-k)*M+24*N+f*9;
 const double *dev=X+l*M+24*N+f*9;
 double wl[]={.4861327,.5875618,.6562725};
 for(int ch=0;ch<2;ch++){
  double total=0.;
  for(int w=0;w<3;w++){
   int h=3*w;
   double diff=ch? 2*base[h+2] : base[h]-base[h+1];
   double dd=ch? 2*dev[h+2] : dev[h]-dev[h+1];
   double lag=.020*wl[w]/diff;
   double loss=1.2732395447351627*fabs(lag);
   total+=k? -loss*dd/diff:loss;
  }
  // M/(4 * 2 * 2*pi^2 * nu^2 * 0.061); sqrt normalization for LM.
  Y[l*W+24*N+4+f*2+ch]=total*.01611/3.;
 }''')
 if os.getenv('WIDE_GAP'):
  gap=float(os.environ['WIDE_GAP']);guard=float(os.getenv('WIDE_GUARD',.01))
  sep=float(os.getenv('WIDE_STOP',.02));dist=float(os.getenv('WIDE_DIST',.019))
  code=code.replace('12.006:i%2?.005:2.01',f'{12+guard}:i%2?{gap}:{2+guard}').replace('i%2?.005:1.01',f'i%2?{gap}:{1+guard}')
  code=code.replace('ttl-79.99',f'ttl-{80-2*guard}').replace('.0193',str(dist))
  code=code.replace('gap]+.004',f'gap]+{sep}').replace('y[51]=.01*(fabs(frac-.5)-.498);',f'y[51]=gap<0?0:.05*({sep}-(.5-fabs(frac-.5))*s[16+gap]);')
 if int(os.getenv('WIDE_FULLSTOP','0')):
  # Test a full flat annulus extended to the adjacent mechanical rims.
  # Vertex clearances are already covered by the stop-fraction constraint.
  code=code.replace('fmin(s[56],r[gap])','r[gap]').replace('fmin(s[56],r[gap+1])','r[gap+1]')
 if os.getenv('WIDE_WEIGHT'):code=code.replace('total*.01611','total*'+str(float(os.environ['WIDE_WEIGHT'])))
 return cp.RawModule(code=code,options=('--std=c++17',))
gpu.mod=compile_kernel()
def combined(z,g,k=1,jac=False,mu=1.,beta=1.,it=3):
 nodes=cp.asarray(grid(k));N=len(nodes)
 B,dim=z.shape;R=dim+1 if jac else 1;count=N*12;M=count*2+52
 S=cp.empty((B,R,61));T=cp.empty((B,R,59));bad=cp.zeros(B,dtype=cp.int32)
 assert z.dtype==cp.float64 and z.flags.c_contiguous and g.flags.c_contiguous and g.dtype==cp.float64
 assert dim==57 or (dim==33 and g.shape==(B,8,3))
 invoke('prepare',B*R,z,g,MODE,B,dim,R,S,T,bad,gpu.efl,gpu.fnum)
 if jac:invoke('chain',B*R*59,S,T,B*R,R)
 Y=cp.zeros((B,59 if jac else 1,M));rad=cp.zeros((B,16,count))
 invoke('rays',B*count,S,nodes,B,R,N,MODE,it,0,Y,rad,bad,bad)
 if jac:
  idx=cp.argmax(rad,axis=2).astype(cp.int32)
  invoke('rays',B*16,S,nodes,B,R,N,MODE,it,1,Y,rad,idx,bad)
  X=T@Y
 else:
  X=Y
  X[:,0,-16:]=cp.max(rad,axis=2)
 target=cp.empty((B,R,N*24+65))
 invoke('center',B*R*4,X,target,nodes,B,R,N,bad,float(beta),gpu.efl)
 invoke('mech',B*R,S,X,target,B,R,N,MODE,bad,float(mu))
 return target
sqp.optical=combined;gpu.optical=combined;optical=combined
if __name__=='__main__':
 gpu.test()
