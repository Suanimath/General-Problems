// Device construction of the actual grid-overlap weights and pupil interpolation operator.
// Compile-time #defines RN, AN, NL, ML. 6 x 8 Gauss pairs by default.
constexpr int Npix=256,LAG=32,NG=NL*ML,NQ=2*NG,NP=RN*AN,NT=2*(LAG+1),NR=8*(3*NQ+1);
constexpr double beta=.8;
DEV double gx(int i,int n){
  double v=cos(PI*(i+.75)/(n+.5));
  for(int j=0;j<10;j++){
    double p=1.,q=v;
    for(int k=2;k<=n;k++){double s=((2.*k-1)*v*q-(k-1.)*p)/k;p=q;q=s;}
    v-=q*(v*v-1)/(n*(v*q-p));
  }
  return (1.+v)*.5;
}
DEV double ch(int i,int n){return cos(PI*(i+.5)/n);}
template<int N> DEV double lagrange(double y,int k,const double*A){
  double out=1.;
  #pragma unroll
  for(int i=0;i<N;i++)if(i!=k)out*=(y-A[i])/(A[k]-A[i]);
  return out;
}
KERNEL void nodes(double*nodes,double2*xy){
  int q=threadIdx.x;
  if(q<NL)nodes[q]=gx(q,NL);
  if(q<ML)nodes[NL+q]=gx(q,ML);
  if(q<NP){
    double u=1.+sqrt(1.-beta*beta),z=ch(q/AN,2*RN)/u,r=2*z/(1.+beta*beta*z*z),v=ch(q%AN,AN);
    xy[q]=make_double2(r*sqrt(1.-v*v),r*v);
  }
}
KERNEL void gridrows(const double*A,double *rows){
  int t=blockIdx.y,j=t>>1,axis=t&1,i=blockIdx.x,k=threadIdx.x;
  double h=j/(Npix-1.),tau=acos(h),si=2.*i/(Npix-1.)-1.,sk=2.*k/(Npix-1.)-1.,sj=2.*(i+j)/(Npix-1.)-1.;
  double s=acos(fmin(1.,fabs(si+h)+h)),st=sin(s);
  bool dz=si*si+sk*sk<=1.,ok=dz&&i+j<Npix&&sj*sj+sk*sk<=1.;
  double y=ok?sk/st:0.;
  y=axis?.5*(1.+y):fabs(y);
  double*q=rows+(t*Npix+i)*(NG+2);
  __shared__ double c[ML];
  for(int b=0;b<ML;b++){
    double v=sumblock(ok?lagrange<ML>(y,b,A+NL):0.);
    if(k==0)c[b]=v;
  }
  double d=sumblock(dz?1.:0.),p=sumblock(ok?1.:0.);
  if(k==0){q[NG]=d;q[NG+1]=p;}
  if(k<NG)q[k]=lagrange<NL>(s/tau,k/ML,A)*c[k%ML];
}
KERNEL void gridweights(const double*rows,double*q){
  int t=blockIdx.y,a=blockIdx.x,i=threadIdx.x;
  double s=sumblock(rows[(t*Npix+i)*(NG+2)+a]);
  if(i==0)q[t*(NG+2)+a]=s;
}
DEV double interp(double x,double y,int k,const double*r,const double*a){
  double t=sqrt(x*x+y*y);
  double z=(1.+sqrt(1.-beta*beta))*t/(1.+sqrt(fmax(0.,1.-beta*beta*t*t))),v=t>0?y/t:0.;
  return lagrange<2*RN>(z,k/AN,r)*lagrange<AN>(v,k%AN,a)+lagrange<2*RN>(z,2*RN-1-k/AN,r)*lagrange<AN>(v,AN-1-k%AN,a);
}
KERNEL void gridmatrix(const double *A,const double *weights,double2*ops,double*mass){
  int t=blockIdx.y,j=t>>1,axis=t&1,b=blockIdx.x,k=threadIdx.x;
  const double*wt=weights+t*(NG+2);
  __shared__ double r[2*RN],a[AN];
  if(k<2*RN)r[k]=ch(k,2*RN);
  if(k<AN)a[k]=ch(k,AN);
  __syncthreads();
  if(k==0){
    double z=0;
    for(int i=0;i<NG;i++)z+=fmax(1e-15,wt[i]);
    mass[t*NQ+b]=fmax(1e-15,wt[b%NG])*wt[NG+1]/(2.*z*wt[NG]);
  }
  if(k>=NP)return;
  double h=j/(Npix-1.),phi=A[b%NG/ML]*acos(h),p=A[NL+b%ML];
  double y=sin(phi)*(axis?2.*p-1.:p),x=(cos(phi)-h)*(b<NG?1.:-1.);
  double u=axis?interp(x-h,y,k,r,a):interp(y,x-h,k,r,a);
  double v=axis?interp(x+h,y,k,r,a):interp(y,x+h,k,r,a);
  ops[(t*NP+k)*NQ+b]=make_double2(u+v,u-v);
}
