
// A reflection of one thin air cavity: exchange the two glass spectra, negate
// and exchange the facing curvatures. This preserves K at every wavelength.
// The translated principal planes are restored *only* in the d line.
D double power(double p,double q,double gap){return p+q-gap*p*q;}
D double bridge_alpha(int option){
 const double branch[8]={0.,.05,.105,.175,.26,.35,.465,.58};
 return branch[option];
}
extern "C" __global__ void shellbank(const double* s,const double* g,const int* pick,const int* ids,
 I pairs,I offset,I seed0,I left,double* bank,double* check){
 int b=blockIdx.x*blockDim.x+threadIdx.x;
 if(b>=pairs*8)return;
 int pair=offset+b/8,option=b%8,j=2*left+1;
 unsigned rand=0x0234c928u ^ unsigned(0x765fd2b9u*(pair+1)) ^ unsigned(seed0*0x4324693bu);
 double *z=bank+STRIDE*b,*v=check+8*b;
 for(int i=0;i<64;i++)z[i]=0.;
 for(int i=0;i<8;i++)v[i]=0.;
 for(int i=0;i<12;i++){
  double n=s[25+3*(i/2)];
  z[i]=100.*s[i]*(n-1.)*((i&1)?-1.:1.);
  if(i<11)z[12+i]=s[12+i]/((i&1)?1.:n);
 }
 Mat target=sub(z,0,11,false);
 z[23]=(s[23]-s[57]*target.a)/.05;
 for(int i=0;i<6;i++){
  int origin=i==left?left+1:(i==left+1?left:i);
  int id=pick[origin];
  if(pair>0&&((i==left&&pair%4!=2)||(i==left+1&&pair%4!=1)||(i==5&&pair%4==0))){
   double u=rnd(rand);
   id=ids[NEAR*origin+1+int(54.*u*u)];
  }
  if(id<0){z[48]=-1.;v[0]=1.;return;}
  for(int l=0;l<3;l++)z[24+3*i+l]=g[3*id+l];
  z[42+i]=id;
 }
 const double* n=z+24+3*left,*m=n+3;
 double p=z[j]*.01,q=z[j+1]*.01,old=z[12+j],k=power(p,q,old);
 if(fabs(k)<1.e-6){z[48]=-1.;v[0]=2.;return;}
 double r=fmin(fmax(s[42+j-1],s[42+j]),fmax(s[42+j+1],s[42+j+2]));
 double x=q+(p-q)*bridge_alpha(option);
 double gap=old,y=p,slack=0.;
 for(int it=0;it<16;it++){
  double den=1.-x*gap;
  if(!(den>.03)){z[48]=-1.;v[0]=3.;return;}
  y=(k-x)/den;
  double curv1=x/(1.-n[1]),curv2=y/(m[1]-1.);
  slack=gap-sag1(curv1,r,0.,0.,0)+sag1(curv2,r,0.,0.,0);
  if(!option||slack>5.e-5)break;
  // Widen only when the provisional caps physically intersect.
  gap+=1.03*(.0001-slack);
 }
 double dl=(old*q-gap*y)/k,dr=(old*p-gap*x)/k;
 z[j]=100.*x;z[j+1]=100.*y;
 z[12+j]=gap;z[12+j-1]+=dl;z[12+j+1]+=dr;
 double err=diff(target,sub(z,0,11,false)),dk=0.;
 for(int l=0;l<3;l++){
  double a=(n[l]-1.)/(n[1]-1.),b0=(m[l]-1.)/(m[1]-1.);
  double k0=power(p*b0,q*a,old),k1=power(x*a,y*b0,gap);
  dk=fmax(dk,fabs(k0-k1));
 }
 z[48]=.05;z[50]=pair;z[51]=2.;z[52]=bridge_alpha(option);z[53]=err;
 z[54]=5.;z[55]=option;
 if(!(err<1.e-10&&z[12+j-1]>.1&&z[12+j+1]>.1)){
  z[48]=-1.;v[0]=4.;
 }
 v[1]=bridge_alpha(option);v[2]=dk;v[3]=err;v[4]=gap;v[5]=slack;v[6]=dl;v[7]=dr;
}
// Same bank of eight candidates for both tracks. Baseline uses the exact power-swap
// member. The second track maximizes feasible opening, then minimizes ray merit.
extern "C" __global__ void selectshell(const double* bank,const double* high,const double* medium,
 const double* low,I pairs,double* Z,double* stage){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=pairs)return;
 double best=1.e100,kept=0.;int alt=0;
 for(int j=0;j<8;j++){
  int idx=8*i+j;
  const double *p=high+4*idx,*q=medium+4*idx,*r=low+4*idx;
  int fail=!p[3]?0:(!q[3]?1:(!r[3]?2:3));
  double merit=(fail==0?p[0]:(fail==1?q[0]:r[0]))+1.e10*fail;
  if(merit<best){best=merit;alt=j;kept=fail;}
 }
 for(int route=0;route<2;route++){
  double* p=Z+(2*i+route)*STRIDE;
  const double* x=bank+(i*8+(route?alt:0))*STRIDE;
  for(int j=0;j<STRIDE;j++)p[j]=x[j];
  p[51]=route;
 }
 stage[3*i]=alt;stage[3*i+1]=kept;stage[3*i+2]=best;
}
extern "C" __global__ void damping(double* Z,I n,double value){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n&&Z[STRIDE*i+48]>0.)Z[STRIDE*i+48]=value;
}
// Reversed materials in every pair, including pair zero. Retain like-for-like comparison.
extern "C" __global__ void stage_stats(const double* value,const double* z,I n,double* out){
 int mode=blockIdx.x;
 double* dst=out+8*mode;
 for(int j=0;j<8;j++)dst[j]=0.;
 dst[3]=1.e80;dst[4]=1.e80;dst[5]=-1.;
 for(int i=mode;i<n;i+=2){
  const double* p=value+4*i,*q=value+4*(i^1),*lens=z+i*STRIDE;
  bool feas=!p[3]&&p[2]>=-1.e-7;
  dst[0]+=!p[3];dst[1]+=feas;dst[2]+=lens[55]>0.;
  if(!p[3])dst[3]=fmin(dst[3],p[1]/625.);
  if(feas&&p[1]/625.<dst[4]){dst[4]=p[1]/625.;dst[5]=lens[50];}
  if(feas&&!q[3]&&q[2]>=-1.e-7){dst[6]+=1.;dst[7]+=p[1]<q[1]-1.e-13;}
 }
}

// After reversing E4/E5, E3 and E4 can have the opposite index ordering.
// Resolve the neighboring contact (E3 rear = stop) by prescribing its *new*
// left principal translation instead of guessing a common radius. All gaps
// and thicknesses are actual ones. The stop is always a refracting sphere.
extern "C" __global__ void slidebank(const double* best,I pairs,double* bank,double* check){
 int b=blockDim.x*blockIdx.x+threadIdx.x;if(b>=8*pairs)return;
 const double* src=best+STRIDE*(2*(b/8)+1);
 double* z=bank+STRIDE*b,*v=check+8*b;
 for(int j=0;j<STRIDE;j++)z[j]=src[j];
 for(int j=0;j<8;j++)v[j]=0.;
 z[51]=2.;
 int h=b%8;z[55]=h;
 if(!h)return;
 Mat target=sub(z,0,11,false);
 double p=.01*z[5],q=.01*z[6],g=z[17],k=power(p,q,g);
 double a=z[31]-1.,d=z[34]-1.;
 if(!(fabs(k)>1.e-6&&d>a+.04)){z[48]=-1.;v[0]=1.;return;}
 double ell=g*q/k,r=g*p/k;
 // Physical E3 center-thickness allowance, in the unscaled reduced chart.
 double room=fmax(0.,z[16]-2.0001/(a+1.));
 const double f[8]={0.,0.,.3,.65,.97,.35,.72,.85};
 const double split[8]={0.,0.,0.,0.,0.,.008,.012,-.001};
 double tau=f[h]*room,e=ell+tau;
 double t=d-a+a*k*e;
 if(!(fabs(t)>1.e-6)){z[48]=-1.;v[0]=2.;return;}
 double c=(k-d*split[h])/t,x=-a*c,y=d*(c+split[h]);
 if(!(fabs(y)>1.e-5)){z[48]=-1.;v[0]=3.;return;}
 double newg=e*k/y,newr=newg*x/k;
 z[5]=100.*x;z[6]=100.*y;z[16]-=tau;z[17]=newg;z[18]+=r-newr;
 double err=diff(sub(z,0,11,false),target);
 if(!(err<1.e-10&&newg>0.&&z[16]>0.&&z[18]>0.)){z[48]=-1.;v[0]=4.;}
 z[52]=tau;z[53]=err;
 v[1]=tau;v[2]=c;v[3]=c+split[h];v[4]=newg;v[5]=r-newr;
 v[6]=err;v[7]=power(x,y,newg)-k;
}
