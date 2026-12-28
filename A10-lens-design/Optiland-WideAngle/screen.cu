// Reuses the ray and tangent types at the start of wide.cu. A point is
// represented at the current vertex plane, with signed phase corrections
// extending to the actual intersection of each cap.
extern "C" __global__ void sample(const double* S,const double* tau,int B,int N,int slot,const double* angle,double* out,int* bad){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 int count=N*N+5;
 if(j>=B*12*count)return;
 int px=j%count,f=j/count,b=f/12,m=f%3;
 double x0=0.,y0=0.;
 if(px>=5){
  x0=2.*((px-5)%N)/(N-1)-1.;
  y0=2.*((px-5)/N)/(N-1)-1.;
  if(x0*x0+y0*y0>1.)return;
 }else{y0=px==1?1.:(px==2?-1.:0.);x0=px==3?1.:(px==4?-1.:0.);}
 int slot_i=slot<8?2*slot-1:slot-8;
 const double* s=S+61*b;
 double ang=angle[f/3];
 V start={0.,sin(ang),cos(ang)},zero={0.,0.,0.};
 double rx=s[56]*x0,ry=s[56]*y0;
 double x=rx/s[59],y=(ry-s[60]*tan(ang))/s[59];
 for(int attempt=0;attempt<8;attempt++){
  Tangent dx={{1.,0.,0.},zero,zero},dy={{0.,1.,0.},zero,zero};
  V q={x,y,0.},v=start;
  double phase=y*start.y,absorption=0.;
  bool retry=false;
  #pragma unroll 1
  for(int i=0;i<16;i++){
   double c=s[i],d=s[16+i],n=s[32+3*(i/2)+m],t=(i%2?n:1./n);
   double h=q.x*q.x+q.y*q.y,bb=v.z-c*(v.x*q.x+v.y*q.y),sq=bb*bb-c*c*h;
   double s2=1.-t*t*(1.-sq);
   if(!(sq>.000001&&bb>0.&&s2>.000001)){bad[b]=1;return;}
   double ca=sqrt(sq),cb=sqrt(s2),L=c*h/(bb+ca);
   V P=q+v*L;
   V normal={-c*P.x,-c*P.y,1-c*P.z};
   double k=cb-t*ca;
   V U=v*t+normal*k;
   if(!(U.z>.07)){bad[b]=1;return;}
   double dist=(d-P.z)/U.z,past=(1.-s[57])*d/U.z;
   if(i<=slot_i){
    tangent(dx,L,dist,c,t,k,v,U,normal,1./ca,1./cb,i,slot>=8?slot_i:-1,slot<8?slot_i:-1,past);
    tangent(dy,L,dist,c,t,k,v,U,normal,1./ca,1./cb,i,slot>=8?slot_i:-1,slot<8?slot_i:-1,past);
   }
   phase+=i%2?n*L+dist:L+n*dist;
   absorption+=tau[24*b+3*(i/2)+m]*(i%2?L:dist);
   q=P+U*dist;q.z=0.;v=U;
   if(i==slot_i){
    V point=slot>=8?P:q-U*past;
    double ex=rx-point.x,ey=ry-point.y;
    if(ex*ex+ey*ey>1.e-24){
     double inv=1./(dx.ts.x*dy.ts.y-dx.ts.y*dy.ts.x);
     x+=(dy.ts.y*ex-dy.ts.x*ey)*inv;
     y+=(dx.ts.x*ey-dx.ts.y*ex)*inv;
     retry=true;break;
    }
   }
  }
  if(retry)continue;
  double* p=out+6*j;
  p[0]=q.x;p[1]=q.y;p[2]=v.x;p[3]=v.y;p[4]=phase;p[5]=exp(-.5*absorption);
  return;
 }
 bad[b]=1;
}
extern "C" __global__ void wavefront(const double *p,const double *X,int B,int N,double *w){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*12*N*N)return;
 int f=j/(N*N);double wl[]={.0004861327,.0005875618,.0006562725};
 const double* h=p+6*(f*(N*N+5));
 const double* r=h+6*(5+j%(N*N));
 if(r[5]==0.)return;
 double x=r[0]-h[0],y=r[1]-h[1],L=x*r[2]+y*r[3];
 double R=hypot(X[f/12],h[1]);
 double t=(x*x+y*y-L*L)/R;
 double phase=(r[4]-h[4]-L+t/(1.+sqrt(1.-t/R)))*6.283185307179586/wl[f%3];
 w[2*j]=r[5]*cos(phase);w[2*j+1]=r[5]*sin(phase);
}
extern "C" __global__ void overlap(const double* p,const double* w,int B,int N,double* out){
 int j=blockIdx.x,t=threadIdx.x,f=j/2,axis=j%2;
 const double* h=p+6*(f*(N*N+5));
 double du=axis?h[20]-h[26]:h[9]-h[15];
 double wl[]={.0004861327,.0005875618,.0006562725};
 double shift=(N-1)*20.*wl[f%3]/fabs(du);
 int q=int(floor(shift)),delta=axis?1:N;
 double a=shift-q;
 const double* v=w+2*f*N*N;
 double en=0.,re=0.,im=0.;
 if(q>=0&&q<N-1)for(int i=t;i<N*N;i+=128){
  double x=v[2*i],y=v[2*i+1];en+=x*x+y*y;
  int b=axis?i%N:i/N;
  if(b+q>=N)continue;
  int k=2*(i+delta*q);
  double u=v[k]*(1.-a),r=v[k+1]*(1.-a);
  if(b+q+1<N){u+=a*v[k+2*delta];r+=a*v[k+2*delta+1];}
  re+=x*u+y*r;im+=y*u-x*r;
 }
 __shared__ double E[128],R[128],I[128];
 E[t]=en;R[t]=re;I[t]=im;
 __syncthreads();
 for(int z=64;z;z/=2){
  if(t<z){E[t]+=E[t+z];R[t]+=R[t+z];I[t]+=I[t+z];}
  __syncthreads();
 }
 if(t==0){
  const double *center=p+6*((f/3*3+1)*(N*N+5));
  double theta=-6.283185307179586*20.*(h[1-axis]-center[1-axis]);
  double real=R[0]/E[0],imag=I[0]/E[0]*(du>0.?-1.:1.);
  out[2*j]=real*cos(theta)-imag*sin(theta);
  out[2*j+1]=real*sin(theta)+imag*cos(theta);
 }
}
