// W6. All optical quantities and derivatives are evaluated on device.
// 8 elements; slot 5 is zero-length, slot 6 is the E3 -> E4 joint stop.
#define KERNEL extern "C" __global__
#define DEV __device__ __forceinline__
#define PI 3.141592653589793238462643383279502884
#ifdef W6_BLEND
__device__ double hom=0.;
__device__ int altstop=4;
KERNEL void aimstage(int side,int j,int n){
  altstop=side;hom=double(j)/double(n);
}
#endif
constexpr double ef=23.52001,fn=3.800002;
#ifdef W6_AIR
constexpr int NZ=31, NV=86;
#else
constexpr int NZ=29, NV=86;
#endif
struct Lens {double a[37],n[24],al[24],xp;};
struct Hit {double x,y,u,v,s,logA;};
struct Ref {double Y,S,R,wx,wy,wl;};
static_assert(sizeof(Lens)==NV*sizeof(double),"bad stride");
DEV double wl0(int w){return w==0?.0004861327:w==1?.0005875618:.0006562725;}
DEV double sq(double x){return x*x;}
DEV double sag(double c,double r){return c*r*r/(1.+sqrt(fmax(5e-5,1.-sq(c*r))));}
DEV void encode(const Lens& L,double*z){
  int i=0;
#ifdef W6_AIR
  for(int k=0;k<15;k++)z[i++]=100.*L.a[k];
  for(int k=0;k<=15;k++)z[i++]=L.a[k+16];
#else
  for(int k=0;k<15;k++)if(k!=6)z[i++]=100.*L.a[k];
  for(int k=0;k<=15;k++)if(k!=5)z[i++]=L.a[k+16];
#endif
}
DEV void chart(Lens& L,const double*z){
  int i=0;
#ifdef W6_AIR
  for(int k=0;k<15;k++)L.a[k]=.01*z[i++];
  for(int k=0;k<=15;k++)L.a[k+16]=z[i++];
#else
  for(int k=0;k<15;k++)L.a[k]=k==6?L.a[5]:.01*z[i++];
  for(int k=0;k<=15;k++)L.a[k+16]=k==5?0.:z[i++];
#endif
  double A=1,B=0,C=0,D=1,X=0,U=1,n=1;
#ifdef W6_BLEND
  double Ak=0.,Bk=0.;
#endif
  for(int k=0;k<16;k++){
#ifndef W6_AIR
    if(k==5)continue;
#endif
    if(k==15)L.a[15]=(C+1/ef)/((1-n)*A);
    double m=k%2==0?L.n[3*(k>>1)+1]:1.;
    double p=(m-n)*L.a[k],t=L.a[k+16]/m;
    C-=p*A;D-=p*B;
    if(k==6){L.a[32]=A*ef/(2*fn); L.a[33]=.5;L.a[34]=1.;L.a[35]=A; L.a[36]=B;}
#ifdef W6_BLEND
    if(k==altstop){Ak=A;Bk=B;}
#endif
    if(k>=6){U-=p*X;X+=t*U;}
    A+=t*C; B+=t*D; n=m;
  }
  L.xp=-X/U;
#ifdef W6_BLEND
  // Blend reduced height, not physical height, to preserve the d-line EPD.
  double A6=L.a[35],B6=L.a[36],S=(1.-hom)*A6+hom*Ak;
  double e=(1.-hom)*B6/A6+hom*Bk/Ak;
  L.a[32]=S*ef/(2*fn);L.a[33]=S*(1.-hom)/A6;L.a[34]=S*hom/Ak;
  L.a[35]=S;L.a[36]=S*e;
  L.xp=-(B-e*A)/(D-e*C);
#endif
}
KERNEL void init0(const Lens*in,Lens*L,double*z){
  int a=blockIdx.x;
  L[a]=in[a];encode(in[a],z+a*NZ);chart(L[a],z+a*NZ);
}
DEV bool shoot(const Lens &L,int w,double angle,double u,double v,Hit &hit,double *h,double &minstep,int &reps){
  double cs,sn; sincos(PI/180.*angle,&sn,&cs);
  const double *a=L.a;
  double dx=a[32]*u,dy=a[32]*v,x0=dx/a[35],y0=(dy-a[36]*sn/cs)/a[35];
  for(int rep=0;rep<13;rep++){
    reps++;
    double x=x0,y=y0,z=0,i=0,j=sn,k=cs,op=sn*y0,atten=0,n=1.,walk=1e3;
    double hx=1,hy=0,hz=0,ix=0,iy=0,iz=0,bx=0,by=1,bz=0,ux=0,uy=0,uz=0;
#ifdef W6_BLEND
    double ex=dx,ey=dy,j00=0.,j01=0.,j10=0.,j11=0.;
    int last=hom==0.?6:hom==1.?altstop:max(altstop,6);
#else
    constexpr int last=6;
#endif
    bool done=true;
    #pragma unroll 1
    for(int p=0;p<16;p++){
#ifndef W6_AIR
      if(p==5)continue;
#endif
      const double c=a[p],m=(p&1)?1.:L.n[3*(p>>1)+w];
      const double aa=z-.5*c*(x*x+y*y+z*z),bb=k-c*(i*x+j*y+k*z);
      const double r=sqrt(bb*bb+2*c*aa);
      const double t=bb>0?-2*aa/(bb+r):(bb-r)/c;
      x+=t*i;y+=t*j;z+=t*k;op+=n*t;
      if(p)walk=fmin(walk,t);
#ifdef W6_AIR
      if(p&1)atten+=L.al[3*((p-1)>>1)+w]*t;
#else
      if((p&1)||p==6)atten+=L.al[3*((p-1)>>1)+w]*t;
#endif
      const double nx=-c*x,ny=-c*y,nz=1-c*z,ca=nx*i+ny*j+nz*k,e=n/m,ct=sqrt(1.-e*e*(1.-ca*ca)),g=ct-e*ca;
      const double I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
      if(!(ca>0.&&ct>0.&&K>0.&&nz>0.&&(p==0||t>=-2.)))return false;
      if(p<=last){
        hx+=t*ix;hy+=t*iy;hz+=t*iz;
        bx+=t*ux;by+=t*uy;bz+=t*uz;
        double l=(hx*nx+hy*ny+hz*nz)/ca,m2=(bx*nx+by*ny+bz*nz)/ca;
        hx-=i*l;hy-=j*l;hz-=k*l;bx-=i*m2;by-=j*m2;bz-=k*m2;
#ifdef W6_BLEND
        if(p==6||p==altstop){
          double k0=(p==6?a[33]:0.)+(p==altstop?a[34]:0.);
          ex-=k0*x;ey-=k0*y;
          j00+=k0*hx;j01+=k0*bx;j10+=k0*hy;j11+=k0*by;
        }
        if(p==last&&ex*ex+ey*ey>4.e-25){
          double det=j00*j11-j01*j10;
          if(!(fabs(det)>1.e-12))return false;
          x0+=(j11*ex-j01*ey)/det;y0+=(j00*ey-j10*ex)/det;
          done=false;break;
        }
#else
        if(p==6){
          double sx=dx-x,sy=dy-y;
          if(sx*sx+sy*sy>4.e-25){
            double det=hx*by-bx*hy;
            x0+=(by*sx-bx*sy)/det; y0+=(hx*sy-hy*sx)/det;
            done=false;break;
          }
        }
#endif
        ix=e*ix-g*c*hx;iy=e*iy-g*c*hy;iz=e*iz-g*c*hz;
        ux=e*ux-g*c*bx;uy=e*uy-g*c*by;uz=e*uz-g*c*bz;
        double l3=(I*ix+J*iy+K*iz)/ct,l4=(I*ux+J*uy+K*uz)/ct;
        ix-=nx*l3;iy-=ny*l3;iz-=nz*l3;ux-=nx*l4;uy-=ny*l4;uz-=nz*l4;
      }
      if(h)h[p]=x*x+y*y;
      i=I;j=J;k=K;z-=a[p+16];n=m;
    }
    if(!done)continue;
    double t=-z/k;hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};
    minstep=walk;
#ifndef W6_AIR
    if(h)h[5]=h[6];
#endif
    return t>0&&isfinite(hit.s)&&isfinite(atten);
  }
  return false;
}
DEV void maxpos(double*a,double v){atomicMax((unsigned long long*)a,__double_as_longlong(fmax(0.,v)));}
DEV double phase(const Hit&h,const Ref&d){
  double x=h.x,y=h.y-d.Y,v=x*h.u+y*h.v;
  double rr=(x*x+y*y-v*v)/d.R;
  return 2.*PI/d.wl*(h.s-d.S-v+rr/(1.+sqrt(1.-rr/d.R)));
}
DEV double sumwarp(double x){
  for(int k=16;k;k>>=1)x+=__shfl_down_sync(0xffffffffu,x,k);
  return x;
}
DEV double sumblock(double x){
  __shared__ double q[32];
  int t=threadIdx.x; double s=sumwarp(x);
  if((t&31)==0)q[t>>5]=s;
  __syncthreads();
  s=t<(blockDim.x>>5)?q[t]:0.;
  s=sumwarp(s);
  __syncthreads();
  if(t==0)q[0]=s;
  __syncthreads();
  s=q[0];
  __syncthreads();
  return s;
}
DEV double maxwarp(double x){
  for(int k=16;k;k>>=1)x=fmax(x,__shfl_down_sync(0xffffffffu,x,k));
  return x;
}
