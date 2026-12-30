
// All optical states, derivatives, candidate IDs, active sets and step decisions stay on GPU.
// Search only uses feasible glass names, but lens geometry may be infeasible until convergence.
// Independent raycheck in r6gpu_audit.cu is applied after the search stage.
using I=long long;
#define PI 3.1415926535897932384626433832795
#define EF 49.50000002
#define FN 4.079999998
#define K 24
#define CNUM 40
#define STRIDE 64
#define LABEL 192
#define NEAR 64
D double sum32(double x){
 #pragma unroll
 for(int d=16;d;d/=2)x+=__shfl_xor_sync(0xffffffff,x,d);
 return x;
}
D double sumblock(double x){
 __shared__ double tmp[32];
 int t=threadIdx.x;
 x=sum32(x);
 if(!(t%32))tmp[t/32]=x;
 __syncthreads();
 double y=(t%32<blockDim.x/32)?tmp[t%32]:0.;
 __syncthreads();return sum32(y);
}
D void wmin(double &x,int &idx){
 #pragma unroll
 for(int d=16;d;d/=2){
  double y=__shfl_xor_sync(0xffffffff,x,d);
  int j=__shfl_xor_sync(0xffffffff,idx,d);
  if(y<x||(y==x&&j<idx)){x=y;idx=j;}
 }
}
D void minblock(double &x,int &idx){
 __shared__ double a[32];
 __shared__ int b[32];
 int t=threadIdx.x;
 wmin(x,idx);
 if(!(t%32)){a[t/32]=x;b[t/32]=idx;}
 __syncthreads();
 x=t%32<blockDim.x/32?a[t%32]:1.e100;
 idx=t%32<blockDim.x/32?b[t%32]:-1;
 __syncthreads();wmin(x,idx);
}
// Right half of the pupil; reflection halves the number of traced rays.
extern "C" __global__ void pupil(I nr,I na,I rim,double* p){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=nr*na+rim+2)return;
 double w=0.,r=0.,ang=0.;
 if(i&&i<=nr*na){
  int k=i-1;
  double x=cos(PI*(k/na+.75)/(nr+.5)),dp=0.;
  for(int it=0;it<16;it++){
   double a=1.,b=0.;
   for(int j=1;j<=nr;j++){
    double g=b;b=a;a=((2.*j-1.)*x*b-(j-1.)*g)/j;
   }
   dp=nr*(x*a-b)/(x*x-1.);
   double h=a/dp;x-=h;if(fabs(h)<1.e-16)break;
  }
  r=sqrt(.5*(1.+x));ang=PI*((k%na+.5)/na-.5);w=1./((1.-x*x)*dp*dp*na);
 }else if(i){
  ang=PI*((i-nr*na-1.)/rim-.5);r=1.;
 }
 p[3*i]=r*cos(ang);p[3*i+1]=r*sin(ang);p[3*i+2]=w;
}
D bool same(const char *x,const char *y){
 for(int i=0;i<LABEL;i++){if(x[i]!=y[i])return false;if(!x[i])return true;}
 return true;
}
extern "C" __global__ void legal(const char* names,const char* banned,const char* chosen,I m,I n,int* mask,int* pick){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m)return;
 for(int j=0;j<n;j++)if(same(names+i*LABEL,banned+j*LABEL))return;
 mask[i]=1;
 for(int j=0;j<6;j++)if(same(names+i*LABEL,chosen+j*LABEL))pick[j]=i;
}
extern "C" __global__ void spectra(const double* g,const int* mask,I m,int* use,int* count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m||!mask[i])return;
 for(int j=0;j<i;j++)if(mask[j]&&g[3*j]==g[3*i]&&g[3*j+1]==g[3*i+1]&&g[3*j+2]==g[3*i+2])return;
 use[i]=1;atomicAdd(count,1);
}
D double sqr(double x){return x*x;}
D void glass(const double* g,double &a,double &b,double &p){
 a=20./g[1];b=50.*(g[0]-g[2])/(g[1]-1.);
 p=1350.*(.3*g[0]+.7*g[2]-g[1])/(g[1]-1.);
}
extern "C" __global__ void nearest(const double* g,const int* use,const int* pick,I m,int* out){
 extern __shared__ double err[];
 int k=blockIdx.x,t=threadIdx.x,base=pick[k];
 if(base<0)return;
 double a0,b0,p0;glass(g+3*base,a0,b0,p0);
 for(int j=t;j<m;j+=blockDim.x){
  double a,b,p;glass(g+3*j,a,b,p);
  err[j]=use[j]?sqr(a-a0)+2.*sqr(b-b0)+3.*sqr(p-p0):1.e80;
 }
 __syncthreads();
 for(int i=0;i<NEAR;i++){
  double e=1.e70;int h=-1;
  for(int j=t;j<m;j+=blockDim.x)if(err[j]<e){e=err[j];h=j;}
  minblock(e,h);
  if(!t){out[k*NEAR+i]=h;if(h>=0)err[h]=1.e80;}
  __syncthreads();
 }
}
struct Mat{double a,b,c,d;};
D Mat sub(const double* z,int first,int last,bool bare){
 Mat m={1.,0.,0.,1.};
 for(int i=first;i<=last;i++){
  double p=bare&&(i==first||i==last)?0.:.01*z[i];
  m.c-=p*m.a;m.d-=p*m.b;
  if(i<last){m.a+=m.c*z[12+i];m.b+=m.d*z[12+i];}
 }
 return m;
}
D unsigned next(unsigned& n){
 n^=n<<13;n^=n>>17;n^=n<<5;return n;
}
D double rnd(unsigned &n){return (next(n)+.5)*2.3283064365386963e-10;}
D double diff(Mat m,Mat p){return fmax(fmax(fabs(m.a-p.a),fabs(m.d-p.d)),fmax(fabs(m.b-p.b),fabs(m.c-p.c)));}
// Compensate an internal power-distribution change using three *separate* surfaces.
// With both outer powers removed, B is affine in the anchor power. A,D set end powers;
// C follows by unimodularity. Each side of the stop can move independently.
D bool redistribute(double* z,int lo,int hi,double amp,unsigned& rng,double& mismatch){
 Mat target=sub(z,lo,hi,false);
 int mid=lo+2+int(next(rng)%2);
 if(fabs(target.b)<.2)return false;
 double other=0.;
 for(int i=lo+1;i<hi;i++){
  if(i==mid)continue;
  double jump=(.2+fabs(z[i]))*amp*(2.*rnd(rng)-1.);
  if(i==hi-2&&hi==11)jump=-other;
  if(i==lo+1)other=jump;
  z[i]+=jump;
 }
 for(int k=lo;k<hi;k++){
  double breadth=(k%2)?1.:.48;
  z[12+k]*=exp(amp*breadth*(2.*rnd(rng)-1.));
 }
 z[mid]=0.;
 Mat u=sub(z,lo,hi,true);
 z[mid]=100.;
 Mat v=sub(z,lo,hi,true);
 if(fabs(v.b-u.b)<1.e-5)return false;
 z[mid]=100.*(target.b-u.b)/(v.b-u.b);
 Mat h=sub(z,lo,hi,true);
 z[lo]=100.*(h.a-target.a)/target.b;
 z[hi]=100.*(h.d-target.d)/target.b;
 mismatch=fmax(mismatch,diff(sub(z,lo,hi,false),target));
 return mismatch<2.e-11;
}
D int alloy(int family,int l){
 // Bit mask, ordered from E1 through E6.
 const int masks[16]={0,8,16,24,32,40,56,1,2,4,5,7,12,53,27,63};
 return (masks[family%16]>>l)&1;
}
extern "C" __global__ void seed(const double* s,const double* g,const int* pick,const int* ids,
 I n,I offset,I random_state,double* out,I sw,double amplitude){
 int b=blockIdx.x*blockDim.x+threadIdx.x;
 if(b>=n)return;
 int pair=offset+b/2,route=b&1;
 unsigned rng=0x9e3779b9u ^ unsigned(0x7932a41bu*(pair+1)) ^ unsigned(random_state*0x192fe58fu);
 double* dst=out+STRIDE*b;
 double x[24],y[24];
 for(int k=0;k<STRIDE;k++)dst[k]=0.;
 for(int i=0;i<12;i++){
  double d=s[25+3*(i/2)];
  x[i]=100.*s[i]*(d-1.)*((i%2)?-1.:1.);
  if(i!=11)x[12+i]=s[12+i]/((i%2)?1.:d);
 }
 Mat tm=sub(x,0,11,false);
 x[23]=(s[23]-s[57]*tm.a)/.05;
 for(int k=0;k<6;k++){
  int f=pair%16,m=pick[k];
  if(m<0){dst[48]=-1.;return;}
  if(alloy(f,k)){
   double u=rnd(rng);int r=(pair<16)?1:1+int(62.*u*u);
   m=ids[k*NEAR+r];
  }
  if(m<0){dst[48]=-1.;return;}
  dst[42+k]=m;
  for(int j=0;j<3;j++)dst[24+3*k+j]=g[3*m+j];
 }
 double err=0.,amp=amplitude*(.25+.75*rnd(rng));
 bool ok=false;
 int mask=1+next(rng)%3;
 for(int t=0;t<6;t++){
  for(int i=0;i<24;i++)y[i]=x[i];
  ok=true;err=0.;
  if(mask&1)ok=redistribute(y,0,5,amp,rng,err);
  if(mask&2)ok=ok&&redistribute(y,6,11,amp,rng,err);
  if(ok){
   double top=0.;
   for(int i=0;i<12;i++)top=fmax(top,fabs(y[i]-x[i]));
   if(top<1.2&&fabs(y[0])>.45)break;
   ok=false;
  }
  amp*=.62;
 }
 for(int i=0;i<24;i++)dst[i]=route&&ok?y[i]:x[i];
 dst[48]=.02;dst[49]=0.;dst[50]=pair;dst[51]=route;dst[52]=route&&ok?amp:0.;
 dst[53]=route&&ok?err:0.;dst[54]=sw;dst[55]=mask;dst[56]=0.;dst[57]=0.;
}
D double step_scale(int i){return (i>=12&&i<23)?3.:1.;}
// Fixed first surface power removes one scale gauge. Every step enforces EFL and F/#.
// Scale and refocus are differentiated exactly; each (b,k) thread computes one column.
extern "C" __global__ void geometry(const double* Z,I n,I R,I sw,double* S,int* bad){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n*R)return;
 int k=j%R,b=j/R;
 const double* z=Z+b*STRIDE;
 double* s=S+47*j;
#ifdef R6_METER
 if(!k)atomicAdd(r6meter+8*int(z[51])+(R>1?1:0),1ULL);
#endif
 double A=1.,B=0.,C=0.,D0=1.,A1=0.,C1=0.,ast=0.,bst=0.,ad=0.;
 for(int i=0;i<12;i++){
  if(i==sw){ast=A;bst=B;ad=A1;}
  double p=.01*z[i],dp=(i==k&&k)?.01:0.;
  C1-=p*A1+dp*A;
  C-=p*A;D0-=p*B;
  if(i<11){
   double h=z[12+i],dh=k==12+i?3.:0.;
   A1+=C1*h+C*dh;A+=C*h;B+=D0*h;
  }
 }
 double sc=-EF*C,ds=-EF*C1;
 if(!(sc>.15&&sc<7.&&ast>.12&&z[48]>0.)){atomicExch(bad+b,1);sc=1.;}
 for(int i=0;i<12;i++){
  double m=z[25+3*(i/2)];
  double factor=.01/(((i%2)?-1.:1.)*(m-1.)*sc);
  s[i]=k?factor*((i==k?1.:0.)-z[i]*ds/sc):z[i]*factor;
  if(i<11){
   double h=(i%2)?1.:m;
   s[12+i]=h*(k?(ds*z[12+i]+sc*(k==12+i?3.:0.)):sc*z[12+i]);
  }
 }
 s[23]=k?EF*A1+(k==23?.05:0.):EF*A+.05*z[23];
 for(int i=0;i<18;i++)s[24+i]=k?0.:z[24+i];
 s[42]=(k?ad:ast)*EF/(2.*FN);s[43]=k?0.:.5;
 s[44]=k?ds:sc;s[45]=k?ad:ast;s[46]=k?0.:bst*sc;
}
extern "C" __global__ void peaks(const double* rad,I N,const int* bad,int* indices){
 int b=blockIdx.x/12;int t=threadIdx.x;
 if(bad[b]){if(!t)indices[blockIdx.x]=0;return;}
 const double* a=rad+blockIdx.x*15*N;
 int ix=-1;double best=1.e60;
 for(int j=t;j<15*N;j+=blockDim.x){
  if(-a[j]<best){best=-a[j];ix=j;}
 }
 minblock(best,ix);if(!t)indices[blockIdx.x]=ix;
}
extern "C" __global__ void chainR6(const double* Y,const double* S,I batch,I R,I N,
 const int* bad,const int* peak,const double* rad,double* X){
 int j=blockIdx.x*blockDim.x+threadIdx.x,m=30*N+12;
 if(j>=batch*R*m)return;
 int t=j/m,i=j%m,k=t%R,b=t/R;
 if(bad[b]){X[j]=0.;return;}
 const double* y=Y+b*(R==1?1:45)*m+i;
 double a=0.;
 if(!k){
  int h=b*12+i-30*N;
  a=i<30*N?*y:rad[h*15*N+peak[h]];
 }else{
  const double* s=S+t*47;
  #pragma unroll 4
  for(int q=0;q<24;q++)a+=s[q]*y[m*(q+1)];
  a+=s[42]*y[43*m];
 }
 X[j]=a;
}
// Compute residuals (micrometres) and their pullbacks. The first point is an unweighted chief.
extern "C" __global__ void residual(const double* X,const double* nodes,I R,I N,const int* bad,double* W){
 int f=blockIdx.x%5,j=blockIdx.x/5,t=threadIdx.x;
 const double* v=X+j*(30*N+12)+f*6*N;
 double* y=W+j*30*N+f*6*N;
 double ym=0.;
 for(int i=t;i<3*N;i+=blockDim.x)ym+=v[2*i+1]*nodes[3*(i%N)+2]/3.;
 ym=sumblock(ym);
 for(int i=t;i<6*N;i+=blockDim.x){
  double w=sqrt(nodes[3*((i/2)%N)+2]/15.);
  y[i]=bad[j/R]?0.:1000.*w*(v[i]-(i%2?ym:0.));
 }
}
D double sag1(double c,double r,double dc,double dr,int k){
 double t=c*r,q=sqrt(fmax(1.e-6,1.-t*t));
 return k?dc*r*r/(q*(1.+q))+dr*t/q:c*r*r/(1.+q);
}
D void mechanical(const double* s,const double* ds,const double* v,const double* u,int k,int N,
 int row,double* p,double protect){
 double e=0.;
 if(row<12){
  int i=row;e=ds[12+i]-(k?0.:(i==11?10.:(i%2?0.:2.))+protect);
 }else if(row<35){
  int i=row<23?row-12:row-23;
  int t=i&~1,h=30*N;
  int a=h+t+(v[h+t]<v[h+t+1]?1:0);
  if(row<23&&(i%2)){
   int b=h+t+2+(v[h+t+2]<v[h+t+3]?1:0);
   if(v[b]<v[a])a=b;
  }
  double r0=sqrt(fmax(1.e-10,v[a])),r=r0+protect,dr=u[a]/(2.*r0);
  if(row<23){
   e=ds[12+i]-sag1(s[i],r,ds[i],dr,k)+sag1(s[i+1],r,ds[i+1],dr,k)-(k?0.:(i%2?0.:1.)+protect);
  }else e=k?-(s[i]<0.?-1.:1.)*(ds[i]*r+s[i]*dr):.999999-fabs(s[i])*r;
 }else if(row==35){
  e=k?0.:80.-protect;
  for(int i=0;i<12;i++)e-=ds[12+i];
 }else{
  int f=row-35,idx=f*6*N+2*N+1;
  double target=EF*tan((f==1?7.:(f==2?10.:(f==3?12.:14.)))*PI/180.);
#ifdef R6_CONTINUATION
  target*=opening;
#endif
  double err=v[idx]-target;
  e=k?(err<0.?u[idx]:-u[idx]):.019999*target-fabs(err);
 }
 *p=e;
}
extern "C" __global__ void inequalities(const double* X,const double* S,I n,I R,I N,const int* bad,double protect,double* A){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*R*CNUM)return;
 int k=i%R,row=(i/R)%CNUM,b=i/(R*CNUM),m=30*N+12;
 if(bad[b]){A[i]=k?0.:-1.e8;return;}
 const double *s=S+47*R*b,*v=X+m*R*b;
 mechanical(s,s+47*k,v,v+m*k,k,N,row,A+i,protect);
}
extern "C" __global__ void loss(const double* W,const double* A,const int* bad,I R,I N,double weight,double* value){
 int b=blockIdx.x,t=threadIdx.x,m=30*N;
 const double* y=W+b*R*m;
 const double* a=A+b*R*CNUM;
 double vs=0.;
 for(int i=t;i<m;i+=blockDim.x)vs+=y[i]*y[i];
 vs=sumblock(vs);
 if(t)return;
 double minsl=1.e8,pen=0.;
 for(int i=0;i<CNUM;i++){minsl=fmin(minsl,a[i*R]);pen+=sqr(fmin(a[i*R],0.));}
 double* p=value+4*b;
 if(bad[b]||!isfinite(vs+pen)){
  p[0]=1.e80;p[1]=1.e80;p[2]=-1.e80;p[3]=1.;
 }else{
  p[0]=vs+weight*pen;p[1]=vs;p[2]=minsl;p[3]=0.;
 }
}

// Gram construction on the GPU. The leading "column" of W is the observed residual itself.
extern "C" __global__ void gram(const double* W,I n,I N,double* H){
 int j=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 if(j>=n*K*K)return;
 int t=j%K,q=(j/K)%K,b=j/(K*K),lane=threadIdx.x%32,m=30*N;
 if(t>q)return;
 const double *a=W+(b*K+t)*m,*c=W+(b*K+q)*m;
 double r=0.;
 for(int i=lane;i<m;i+=32)r+=a[i]*c[i];
 r=sum32(r);
 if(!lane){H[j]=r;H[(b*K+t)*K+q]=r;}
}
#define P 23
// Damped GN with A*z >= -a. Eliminate the geometry to an inequality LCP.
// Principal pivots exchange a slack and its multiplier. A negative active multiplier
// is grounds for a reverse pivot, not a free unilateral relaxation.
extern "C" __global__ void schur(const double* H,const double* A,const double* Z,
 const int* bad,double trust,double* step,double* report){
 __shared__ double h[P][P*2],r[P],col[P],row[P*2],Dinv[P],d[P];
 __shared__ double U[CNUM][P],Q[CNUM][CNUM+1],x[CNUM+1],y[CNUM],norm[CNUM];
 __shared__ int active[CNUM],pivot,passes,invalid;
 int b=blockIdx.x,t=threadIdx.x;
 const double* h0=H+b*K*K;const double* a=A+b*CNUM*K;
 const double* z=Z+b*STRIDE;
 double* v=step+b*K;double* info=report+b*4;
 if(!t){invalid=bad[b];passes=0;v[0]=0.;}
 if(t<P)Dinv[t]=rsqrt(fmax(1.e-30,h0[(t+1)*(K+1)]+z[48]));
 __syncthreads();
 if(invalid){
  if(t<K)v[t]=0.;
  if(t<4)info[t]=-1.;
  return;
 }
 for(int j=t;j<P*P*2;j+=blockDim.x){
  int i=j/(2*P),k=j%(2*P);
  h[i][k]=(k>=P?(k==i+P?1.:0.):
           (h0[(i+1)*K+k+1]+(i==k?z[48]:0.))*Dinv[i]*Dinv[k]);
 }
 __syncthreads();
 #pragma unroll 1
 for(int p=0;p<P;p++){
  if(t<P)col[t]=h[t][p];
  if(t<2*P)row[t]=h[p][t];
  __syncthreads();
  double piv=fmax(1.e-18,col[p]);
  if(!t&&!(col[p]>1.e-18))invalid=1;
  for(int j=t;j<P*P*2;j+=blockDim.x){
   int i=j/(2*P),k=j%(2*P);
   double r0=row[k]/piv;
   h[i][k]=i==p?r0:h[i][k]-col[i]*r0;
  }
  __syncthreads();
 }
 for(int j=t;j<P*P;j+=blockDim.x){
  int i=j/P,k=j%P;
  h[i][k]=.5*(h[i][P+k]+h[k][P+i])*Dinv[i]*Dinv[k];
 }
 __syncthreads();
 for(int j=t;j<(CNUM+1)*P;j+=blockDim.x){
  int i=j/P,k=j%P;
  double f=0.;
  for(int l=0;l<P;l++)f+=h[k][l]*(i==CNUM?-h0[l+1]:a[i*K+1+l]);
  if(i==CNUM)r[k]=f;else U[i][k]=f;
 }
 __syncthreads();
 for(int j=t;j<CNUM*(CNUM+1);j+=blockDim.x){
  int i=j/(CNUM+1),k=j%(CNUM+1);
  double f=k==CNUM?a[i*K]:0.;
  for(int l=0;l<P;l++)f+=a[i*K+l+1]*(k==CNUM?r[l]:U[k][l]);
  Q[i][k]=f;
  if(k==i){norm[i]=rsqrt(fmax(1.e-24,f));active[i]=0;}
 }
 __syncthreads();
 for(int j=t;j<CNUM*(CNUM+1);j+=blockDim.x){
  int i=j/(CNUM+1),k=j%(CNUM+1);
  Q[i][k]=Q[i][k]*norm[i]*(k==CNUM?1.:norm[k])+(i==k?2.e-14:0.);
 }
 __syncthreads();
 #pragma unroll 1
 for(int it=0;it<64;it++){
  if(!t){
   int pp=-1;
   // Least-index criss-cross rule. The regularization handles redundant rows.
   for(int i=0;i<CNUM;i++){
    if(Q[i][CNUM]<-1.e-12&&Q[i][i]>1.e-16){pp=i;break;}
   }
   pivot=pp;if(pp>=0){passes++;active[pp]^=1;}
  }
  __syncthreads();
  int p=pivot;if(p<0)break;
  if(t<=CNUM)x[t]=Q[p][t];
  if(t<CNUM)y[t]=Q[t][p];
  __syncthreads();
  double h1=1./x[p];
  for(int j=t;j<CNUM*(CNUM+1);j+=blockDim.x){
   int i=j/(CNUM+1),k=j%(CNUM+1);
   if(i==p)Q[i][k]=k==p?h1:-x[k]*h1;
   else if(k==p)Q[i][k]=y[i]*h1;
   else Q[i][k]-=y[i]*h1*x[k];
  }
  __syncthreads();
 }
 if(t<P){
  double val=r[t];
  for(int i=0;i<CNUM;i++)if(active[i])val+=U[i][t]*norm[i]*Q[i][CNUM];
  d[t]=val;
 }
 __syncthreads();
 double len=sqrt(sumblock(t<P?d[t]*d[t]:0.));
 double mult=fmin(1.,trust/fmax(len,1.e-30));
 if(!t){
  double minsl=1.e9,minmu=1.e9;
  for(int i=0;i<CNUM;i++){
   double c=a[i*K];
   for(int j=0;j<P;j++)c+=a[i*K+j+1]*d[j];
   minsl=fmin(minsl,c);
   if(active[i])minmu=fmin(minmu,norm[i]*Q[i][CNUM]);
  }
  if(!(isfinite(len)&&isfinite(minsl)&&passes<64))invalid=1;
  info[0]=invalid?-1.:passes;info[1]=len;info[2]=minsl;info[3]=minmu;
 }
 __syncthreads();
 if(t<P)v[t+1]=invalid?0.:mult*d[t]*step_scale(t+1);
}
D double line_scale(int i){return i==0?1.:(i==1?.5:(i==2?.125:.03125));}
extern "C" __global__ void line_search(const double* Z,const double* step,I n,I trials,double* X){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*trials*STRIDE)return;
 int k=i%STRIDE,b=(i/STRIDE)/trials,j=(i/STRIDE)%trials;
 X[i]=Z[b*STRIDE+k]+(k<K?line_scale(j)*step[b*K+k]:0.);
}
extern "C" __global__ void accept(double* Z,const double* X,const double* old,const double* newer,
 const double* info,I n,I trials,double* record){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=n)return;
 double* z=Z+b*STRIDE;
 const double* start=old+b*4;
 int best=-1;double score=start[0];
 for(int j=0;j<trials;j++){
  int i=b*trials+j;
  if(newer[4*i]<score){score=newer[4*i];best=j;}
 }
 const double *p=best<0?start:newer+(b*trials+best)*4;
 if(best>=0){
  const double* chosen=X+(b*trials+best)*STRIDE;
  for(int i=1;i<K;i++)z[i]=chosen[i];
  z[49]+=1.;
 }
 if(z[48]>0.)z[48]=fmax(1.e-8,fmin(1.e9,z[48]*(best<0?8.:(best==0?.32:(best==1?.9:2.4)))));
 z[56]+=info[b*4]<0.?1.:0.;
 z[57]+=start[3];
 z[58]=p[0];z[59]=p[1];z[60]=p[2];z[61]=p[3];z[62]=best;z[63]=info[b*4];
 if(record){
  double* dst=record+8*b;
  dst[0]=p[0];dst[1]=p[1];dst[2]=p[2];dst[3]=best;dst[4]=z[48];
  dst[5]=info[4*b];dst[6]=info[4*b+1];dst[7]=info[4*b+2];
 }
}
// Champion and paired statistics are computed inside CUDA as well.
extern "C" __global__ void shortlist(const double* z,const double* val,I n,I keep,double* dest,double* stats){
 int mode=blockIdx.x,t=threadIdx.x;
 extern __shared__ double score[];
 double eligible=0.,traced=0.,nonbase=0.,wins=0.,joint=0.,failsteps=0.;
 for(int j=t;j<n/2;j+=blockDim.x){
  int b=2*j+mode;const double *p=z+b*STRIDE,*w=val+4*b,*q=val+4*(b^1);
  bool ok=!w[3]&&w[2]>=-1.e-7;
  bool nonref=int(p[50])%16;
  score[j]=w[3]?1.e70:w[0]+(ok?0.:1.e8);
  traced+=!w[3];eligible+=ok;nonbase+=ok&&nonref;
  joint+=ok&&!q[3]&&q[2]>=-1.e-7;
  wins+=ok&&!q[3]&&q[2]>=-1.e-7&&w[1]<q[1]-1.e-13;
  failsteps+=p[56];
 }
 __syncthreads();
 double* st=stats+mode*12;
 traced=sumblock(traced);eligible=sumblock(eligible);nonbase=sumblock(nonbase);
 joint=sumblock(joint);wins=sumblock(wins);failsteps=sumblock(failsteps);
 if(!t){
  st[0]=traced;st[1]=eligible;st[2]=nonbase;st[3]=joint;st[4]=wins;st[5]=failsteps;
  st[6]=1.e80;st[7]=1.e80;st[8]=-1.;st[9]=-1.;st[10]=0.;st[11]=0.;
  for(int b=mode;b<n;b+=2){
   const double *p=z+b*STRIDE,*w=val+4*b;
   if(!w[3]&&w[2]>=-1.e-7){
    if(w[1]/625.<st[6]){st[6]=w[1]/625.;st[8]=p[50];}
    if(int(p[50])%16&&w[1]/625.<st[7]){st[7]=w[1]/625.;st[9]=p[50];}
   }
   st[10]=fmax(st[10],p[53]);st[11]+=p[52]>0.;
  }
 }
 __syncthreads();
 for(int j=0;j<keep;j++){
  // If possible retain at least one true glass replacement for detailed auditing.
  int idx=-1;double best=1.e100;
  for(int i=t;i<n/2;i+=blockDim.x){
   int b=2*i+mode;
   double q=score[i]+((j==1&&!(int(z[b*STRIDE+50])%16))?1.e12:0.);
   if(q<best){best=q;idx=i;}
  }
  minblock(best,idx);
  int row=((2*j+mode)*STRIDE);
  for(int i=t;i<STRIDE;i+=blockDim.x)dest[row+i]=z[(2*idx+mode)*STRIDE+i];
  if(!t)score[idx]=1.e90;
  __syncthreads();
 }
}
extern "C" __global__ void convert(const double* S,const double* X,I n,I N,I stop,double extra,
 const int* bad,double* phys){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=n)return;
 const double *s=S+47*b,*x=X+(30*N+12)*b+30*N;
 double *f=phys+b*60;
 for(int i=0;i<42;i++)f[i]=s[i];
 for(int i=0;i<12;i++)f[42+i]=i==stop?s[42]:sqrt(fmax(0.,x[i]))+extra;
 f[54]=s[42];f[55]=s[45];f[56]=s[46];f[57]=EF;f[58]=FN;
 f[59]=0.;for(int i=0;i<12;i++)f[59]+=s[12+i];
}
// Symmetric CUDA-only finite differences for an implementation check.
extern "C" __global__ void perturb(const double* z,double* zz,double eps){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=STRIDE*P*2)return;
 int col=1+i/(2*STRIDE),sign=(i/STRIDE)%2;
 zz[i]=z[i%STRIDE]+(i%STRIDE==col?(sign?-1.:1.)*eps*step_scale(col):0.);
}
extern "C" __global__ void verify_jac(const double* W,const double* A,
 const double* Wp,const double* Ap,I N,double eps,double* out){
 int col=blockIdx.x,t=threadIdx.x,m=30*N;
 double err=0.,base=0.,dg=0.,da=0.;
 for(int i=t;i<m;i+=blockDim.x){
  double dd=(Wp[(2*col)*m+i]-Wp[(2*col+1)*m+i])/(2.*eps);
  err+=sqr(dd-W[(col+1)*m+i]);base+=dd*dd;
 }
 for(int i=t;i<CNUM;i+=blockDim.x){
  double dd=(Ap[2*col*CNUM+i]-Ap[(2*col+1)*CNUM+i])/(2.*eps);
  dg+=sqr(dd-A[i*K+col+1]);da+=dd*dd;
 }
 err=sumblock(err);base=sumblock(base);dg=sumblock(dg);da=sumblock(da);
 if(!t){out[2*col]=sqrt(err/fmax(1.e-24,base));out[2*col+1]=sqrt(dg/fmax(1.e-24,da));}
}
