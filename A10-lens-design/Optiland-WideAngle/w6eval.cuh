// 12 groups of true chief, four cardinal and interpolant nodes. The
// remaining angular samples cover 28..30 deg finely for the distortion max.
constexpr int ND=33, NC=31+28+2+2*ND, NY=16;
constexpr int Ntrace=12*(NP+5+RIM)+ND;
struct Env {
  double h[16], walk, dist[ND];
  int bad, reps;
};
static_assert(sizeof(Env)==(18+ND)*sizeof(double),"env layout");
struct Quality {double m[8],v,flux,slack,bad,walk,reps,maxdist,aligned;};
static_assert(sizeof(Quality)==NY*sizeof(double),"score stride");
DEV double fdeg(int i){
  const double v[]={10,20,30,2,5,7.5,12.5,15,17.5,22.5,24,25,26,26.75,27.25,27.625,27.875};
  return i<17?v[i]:(28.+(i-17)*.125);
}
KERNEL void launch(const Lens*Ls,const double2*xy,Env*es,Ref*refs,double2*waves){
  int t=threadIdx.x,b=blockIdx.x,j=blockIdx.y;
  double u=0,v=0,deg;int w;
  const Lens &L=Ls[b];
  Env &env=es[b];
  if(j<12){
    deg=(j/3)*10.;w=j%3;
    if(t==1)v=1.;
    if(t==2)v=-1.;
    if(t==3)u=1.;
    if(t==4)u=-1.;
    if(t>=5&&t<5+NP){u=xy[t-5].x;v=xy[t-5].y;}
    if(t>=5+NP&&t<5+NP+RIM)sincos((t-5-NP+.5)*PI/RIM,&u,&v);
  }else{
    deg=t<ND?fdeg(t):0.;w=1;
  }
  bool task=t<(j<12?5+NP+RIM:ND);
  int it=0;
  double h[16]={},walk=1.e4;
  Hit r={};bool good=true;
  if(task)good=shoot(L,w,deg,u,v,r,j<12?h:nullptr,walk,it);
  if(!good)atomicAdd(&env.bad,1);
  if(j==12&&t<ND)env.dist[t]=good?r.y/(ef*tan(PI/180.*deg))-1.:3.;
  if(j<12)for(int i=0;i<16;i++){
    double m=maxwarp(task&&good?h[i]:0.);
    if((t&31)==0)maxpos(&env.h[i],m);
  }
  double wm=maxwarp(task&&good?1024.-walk:0.);
  if((t&31)==0)maxpos(&env.walk,wm);
  double nws=sumwarp(it);
  if((t&31)==0)atomicAdd(&env.reps,(int)nws);
  if(j==12)return;
  __shared__ Hit cr[5];
  __shared__ Ref a;
  if(t<5)cr[t]=r;
  __syncthreads();
  if(t==0){
    a={cr[0].y,cr[0].s,sqrt(sq(cr[0].y)+sq(L.xp)),cr[3].u-cr[4].u,cr[1].v-cr[2].v,wl0(w)};
    refs[b*12+j]=a;
    if(!(a.R>0&&fabs(a.wx)>1e-6&&fabs(a.wy)>1e-6))atomicAdd(&env.bad,1);
  }
  __syncthreads();
  if(t>=5&&t<5+NP){
    double ph=good?phase(r,a):0.;
    if(!isfinite(ph)){atomicAdd(&env.bad,1);ph=0.;}
    if(!good)r.logA=0.;
    waves[(b*12+j)*NP+t-5]=make_double2(r.logA,ph);
  }
}
// Compare an optional cap guard to a smoothed common radius at each joint.
KERNEL void geom(const Lens*Ls,const Env*es,double*cs,Quality*quality){
  int b=blockIdx.x;
  const Env &env=es[b];const double*a=Ls[b].a;
  double *c=cs+b*NC,h[16],R[16];
  for(int i=0;i<16;i++)h[i]=sqrt(env.h[i])*1.000010+.000120;
  for(int i=0;i<16;i+=2)R[i]=R[i+1]=fmax(h[i],h[i+1]);
  int k=0;
#ifdef W6_AIR
  for(int i=0;i<16;i++){
    if(i>=5&&i<=8)c[k++]=.999954-fabs(a[i])*R[i];
    else{
      c[k++]=.999954-a[i]*R[i];c[k++]=.999954+a[i]*R[i];
    }
  }
  c[k++]=1024.-env.walk-.00010;
#else
  R[4]=R[5]=R[6]=R[7]=fmax(R[4],R[7]);
  for(int i=0;i<16;i++)if(i!=6){
    if(i==5){
      c[k++]=.999954-a[i]*h[4];c[k++]=.999954-a[i]*h[5];c[k++]=.999954-a[i]*h[7];
    }else{
      c[k++]=.999954-a[i]*R[i];c[k++]=.999954+a[i]*R[i];
    }
  }
#endif
  double ttl=0.;
  for(int i=0;i<16;i++){
    ttl+=a[i+16];if(i==15)continue;
#ifndef W6_AIR
    if(i==5)continue;
#endif
    double r=fmin(R[i],R[i+1]);
    c[k++]=a[i+16]-(i%2?.0003:2.00006);
    c[k++]=a[i+16]+sag(a[i+1],r)-sag(a[i],r)-(i%2?.0003:1.00006);
  }
  c[k++]=a[31]-12.00006;
  c[k++]=79.99988-ttl;
  double mx=0;
  for(int i=0;i<ND;i++){
    double v=env.dist[i];mx=fmax(mx,fabs(v));
    c[k++]=(.019998-v)*15.;c[k++]=(.019998+v)*15.;
  }
  double slack=1.e4;
  bool bad=env.bad||!(a[32]>0)||k!=NC;
#ifndef W6_AIR
  bad=bad||!(a[5]>=0.);
#endif
  for(int i=0;i<NC;i++){if(!isfinite(c[i]))bad=true;slack=fmin(slack,c[i]);}
  Quality&y=quality[b];
  y.bad=bad?env.bad+1:0.;y.reps=env.reps;y.slack=slack;y.walk=1024.-env.walk;y.maxdist=mx;
}
// Frequency-interpolated pair correlations. Energies are monochromatic
// integrals of squared amplitudes, never used for extra colour weighting.
KERNEL void energy(const double2*op,const double*mass,const double2*waves,double*E){
  int ij=12*blockIdx.x+blockIdx.y,t=threadIdx.x;
  __shared__ double a[NP];
  if(t<NP)a[t]=waves[ij*NP+t].x;
  __syncthreads();
  double w=0.;
  if(t<NQ){
    #pragma unroll 3
    for(int k=0;k<NP;k++)w=fma(a[k],op[k*NQ+t].x,w);
    w=exp(w)*mass[t];
  }
  double s=sumblock(w);
  if(t==0)E[ij]=s;
}
constexpr int NPQ=6*NQ;
KERNEL void pairs(const double2*op,const double*mass,const double2*waves,const double*E,const Ref*refs,
                    double2*out,double*blend,Env*es){
  int b=blockIdx.x,t=threadIdx.x,s=blockIdx.y,w=s%3,axis=(s/3)&1,f=s/6,ij=b*12+3*f+w;
  Ref a=refs[ij];
  double width=axis?a.wx:a.wy;
  double l=20.*a.wl*(Npix-1.)/fabs(width);
  if(!(l>=0&&l<LAG)){if(t==0)atomicAdd(&es[b].bad,1);l=0.;}
  int lo=(int)l,m=(lo<<1)+axis;
  if(t==0)blend[b*24+s]=l-lo;
  __shared__ double2 uv[NP];
  if(t<NP)uv[t]=waves[ij*NP+t];
  __syncthreads();
  if(t>=NQ)return;
  double shift=axis?0.:-40.*PI*(a.Y-refs[ij-w+1].Y);
  for(int g=0;g<2;g++,m+=2){
    double A=0.,P=0.;
    #pragma unroll 3
    for(int k=0;k<NP;k++){
      double2 h=op[(m*NP+k)*NQ+t];
      A=fma(uv[k].x,h.x,A);P=fma(uv[k].y,h.y,P);
    }
    double q=shift+(width>0.?-P:P);
    double H=exp(A)*mass[m*NQ+t]*(g?l-lo:1.-(l-lo))/(3.*E[ij]);
    out[(b*24+s)*(2*NQ)+g*NQ+t]=make_double2(H,q);
  }
}
#ifdef W6_GUIDE
__device__ int phaseguide=0;
KERNEL void setguide(int kind){phaseguide=kind;}
#endif
KERNEL void residual(const double2*out,const double*blend,double*r,Quality*quality,double*bound,Env*env){
  int b=blockIdx.x,s=blockIdx.y,t=threadIdx.x,si=b*8+s;
  const double2*q=out+si*NPQ;
#ifdef W6_GUIDE
  if(phaseguide){
    // Nonnegative pair amplitudes. The chief position has already been
    // registered once. Remove only one common phase per field/direction.
    double e=0.,u=0.;
    for(int k=t;k<NPQ;k+=blockDim.x){e+=q[k].x;u+=q[k].x*q[k].y;}
    e=sumblock(e);u=sumblock(u);
    double center=(s&1)?0.:u/fmax(1.e-25,e);
    double v=0.;
    for(int k=t;k<NPQ;k+=blockDim.x)v+=q[k].x*sq(q[k].y-center);
    v=.5*sumblock(v);
    double d=fabs(1.-e);
    // kind 1 is an upper model for this quadrature. kind 2 is a
    // deliberately gentler quadratic bootstrap for remote starts.
    double c=phaseguide==1?2.*d+v:.10;
    double *res=r+si*(3*NQ+1);
    if(t==0){
      if(!(e>0.)||!isfinite(v))atomicAdd(&env[b].bad,1);
      quality[b].m[s]=1.-sqrt(d*d+c*v);bound[si]=e;
      res[0]=d*.35355339059327376220;
    }
    for(int w=0;w<3;w++){
      double f=blend[si*3+w],a=0.,z=0.;
      if(t<NQ){
        auto A=q[2*w*NQ+t],B=q[(2*w+1)*NQ+t];
        a=.25*sqrt(fmax(0.,c*A.x))*(A.y-center);
        z=.25*sqrt(fmax(0.,c*B.x))*(B.y-center);
      }
      double y=sqrt(1.-f)*a+sqrt(f)*z;
      double p=sumblock(a*a+z*z),n=sumblock(y*y);
      if(p>1.e-32&&n<1.e-32&&t==0)atomicAdd(&env[b].bad,1);
      if(t<NQ)res[1+w*NQ+t]=n>1.e-32?y*sqrt(p/n):0.;
    }
    return;
  }
#endif
  double re=0.,im=0.,en=0.;
  for(int k=t;k<NPQ;k+=blockDim.x){
    double z,v;sincos(q[k].y,&z,&v);
    re+=q[k].x*v;im+=q[k].x*z;en+=q[k].x;
  }
  re=sumblock(re);im=sumblock(im);en=sumblock(en);
  if(s&1)im=0.;
  double v=sqrt(re*re+im*im),angle=atan2(im,re),c=.25*(2.-en-v);
  double *res=r+si*(3*NQ+1);
  if(t==0){
    if(!(c>0.)||!isfinite(v)||((s&1)&&re<=0.))atomicAdd(&env[b].bad,1);
    quality[b].m[s]=v;bound[si]=en;
    res[0]=(1.-en)*.35355339059327376220;
  }
  for(int w=0;w<3;w++){
    double f=blend[si*3+w],a=0.,z=0.;
    if(t<NQ){
      auto A=q[2*w*NQ+t],B=q[(2*w+1)*NQ+t];
      a=sqrt(fmax(0.,c*A.x))*sin(.5*(A.y-angle));
      z=sqrt(fmax(0.,c*B.x))*sin(.5*(B.y-angle));
    }
    double y=sqrt(1.-f)*a+sqrt(f)*z;
    double p=sumblock(a*a+z*z),u=sumblock(y*y);
    if(p>1.e-32&&u<1.e-32&&t==0)atomicAdd(&env[b].bad,1);
    if(t<NQ)res[1+w*NQ+t]=u>1.e-32?y*sqrt(p/u):0.;
  }
}
KERNEL void finalize(const double*E,const double*bound,const Env*e,Quality*Q){
  int b=blockIdx.x;Quality&y=Q[b];
  double val=0.,lb=0.,flux=1.;
  for(int i=0;i<8;i++){val+=sq(1.-y.m[i]);lb+=sq(1.-bound[b*8+i]);}
  for(int i=0;i<12;i++)flux=fmin(flux,E[b*12+i]);
  if(e[b].bad||!(flux>0.)||!isfinite(val))y.bad+=e[b].bad+1;
  y.v=y.bad?1.e3:val*.125;
  y.flux=flux;y.aligned=lb*.125;
  // A failed trace never has a usable score or Jacobian. Keep its rejection
  // record serializable even if the reference sphere was singular.
  if(y.bad){
    for(int i=0;i<8;i++)y.m[i]=0.;
    y.flux=0.;y.aligned=1.e3;
    if(!isfinite(y.slack))y.slack=-1.e3;
    if(!isfinite(y.walk))y.walk=-1.e3;
    if(!isfinite(y.maxdist))y.maxdist=1.e3;
  }
}
KERNEL void rescheck(const double*r,const Quality*quality,double*out){
  int b=blockIdx.x,t=threadIdx.x;
  double h=0.;for(int i=t;i<NR;i+=blockDim.x)h+=sq(r[b*NR+i]);
  h=sumblock(h);
  if(t==0){
    out[2*b]=quality[b].bad?-1.:h;
    out[2*b+1]=quality[b].bad?-1.:h-quality[b].v;
  }
}
