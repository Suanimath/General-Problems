// Adapted from this directory’s adjoint.cu. Original unchanged.
// Analytic geometric-optics gradients including implicit differentiation of the stop aim.
// s = [12 curvatures,12 distances,18 indices,stop radius, fraction,scale,A,B]
#define D __device__ __forceinline__
#ifdef R6_METER
// The two search tracks and a separate shared screen. Keep rejected work visible.
__device__ unsigned long long r6meter[24];
extern "C" __global__ void budget(unsigned long long *out){
 int i=threadIdx.x;
 if(i<24){out[i]=r6meter[i];r6meter[i]=0;}
}
#endif
#ifdef R6_CONTINUATION
__device__ double opening=1.;
extern "C" __global__ void aperture(double u){opening=u;}
#endif
struct V {
 double x,y,z;
 D V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 D V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 D V operator*(double k)const{return {k*x,k*y,k*z};}
};
D double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
struct Step {V P,U;double L;};
struct Tangent { V q,v,ts; };
D V intercept(V a,V u){return a-u*(a.z/u.z);}
D void tangent(Tangent &t,double L,double s,double c,double n,double k,V v,V u,V N,double ia,double ib,int i,int face,int gap,double past){
 V p=t.q+t.v*L;
 p=p-v*(dot(p,N)*ia);
 V b=t.v*n-p*(k*c);
 t.v=b-N*(dot(b,u)*ib);
 if(i==face)t.ts=p;
 if(i==gap)t.ts=intercept(p+t.v*(s-past),u);
 t.q=intercept(p+t.v*s,u);
}
D V XY(double x,double y,V u){return {x,y,-(x*u.x+y*u.y)/u.z};}
D double relative(const double *s,int i,int wave){
 double n=s[24+3*(i/2)+wave];return (i&1)?n:1./n;
}
// Reverse Snell refraction via U = tau V + k N, U.U=1. Reverse cap intersection via Z=c(P.P)/2.
D void back(const Step *steps,V inc,const double *s,int wave,int face,int gap,V stopgrad,double px,double py,int channel,int surf,double *g,int M){
 V q={channel==0?1.:0.,channel==1?1.:0.,0.},u={0,0,0};
 double df=0.,dn=0.;
 #pragma unroll 1
 for(int i=11;i>=0;i--){
  Step H=steps[i];
  V P=H.P,U=H.U,V0=i?steps[i-1].U:inc;
  double c=s[i],d=s[12+i],tau=relative(s,i,wave);
  V N={-c*P.x,-c*P.y,1-c*P.z};
  V p=XY(q.x,q.y,U);
  u=u+p*((d-P.z)/U.z);
  double dd=-p.z;
  if(i==gap){
   V e=XY(stopgrad.x,stopgrad.y,U);
   u=u+e*((s[43]*d-P.z)/U.z);
   p=p+e;dd-=s[43]*e.z;df=-d*e.z;
  }
  if(i==face)p=p+stopgrad;
  if(i==surf){p.x+=2*P.x;p.y+=2*P.y;}
  const double ca=dot(V0,N),cb=dot(U,N);
  double k=cb-tau*ca;
  V w=u-U*(dot(u,N)/cb);
  dn+=dot(w,V0)*((i&1)?1.:-tau*tau);
  if((i&1)==0){
   g[(25+3*(i/2)+wave)*M]=dn;
   dn=0.;
  }
  p=p-w*(k*c);
  double gamma=dot(p,V0)/ca;
  g[(1+i)*M]=.5*gamma*dot(P,P)-k*dot(w,P);
  g[(13+i)*M]=dd;
  q=p-N*gamma;
  u=w*tau+q*H.L;
 }
 g[43*M]=-stopgrad.x*px-stopgrad.y*py;
 g[44*M]=df;
}
extern "C" __global__ void rays(const double* S,const double* nodes,long long B,long long R,long long N,long long mode,long long it,long long radii,
 double *Y,double *rad,const int *which,int *bad
#ifdef R6_METER
 ,const double* state
#endif
 ){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 int count=15*N,total=radii?12:count;
 if(j>=B*total)return;
 int b=j/total,surf=radii?j%12:-1;
#ifdef R6_METER
 unsigned long long *meter=r6meter+8*int(state[64*b+51]);
 if(j%total==0)atomicAdd(meter+(radii?5:2),(unsigned long long)total);
#endif
 int rid=radii?which[j]:j%count;
 int field=rid/(N*3),wave=(rid/N)%3,pupil=rid%N;
 int face=mode>=6?mode-6:-1, gap=mode>=6?-1:2*mode-1;
 const double *s=S+47*(b*R);
 double theta=(field==0?0:field==1?7:field==2?10:field==3?12:14)*.017453292519943295;
#ifdef R6_CONTINUATION
 theta=atan(tan(theta)*opening);
#endif
 V inc={0.,sin(theta),cos(theta)};
 double px=nodes[3*pupil],py=nodes[3*pupil+1],rx=px*s[42],ry=py*s[42];
#ifdef R6_CONTINUATION
 px*=opening;py*=opening;rx*=opening;ry*=opening;
#endif
 double x=rx/s[45],y=(ry-s[46]*tan(theta))/s[45];
 int M=count*2+12;
 double *out=Y+b*(R>1?45:1)*M+(radii?2*count+surf:2*rid);
 if(atomicAdd(bad+b,0))return;
#ifdef R6_METER
 atomicAdd(meter+(radii?6:3),1ULL);
#endif
 Step steps[12];
 V zero={0,0,0};
 for(int attempt=0;attempt<=it;attempt++){
  Tangent dx={{1,0,0},zero,zero},dy={{0,1,0},zero,zero};
  V v=inc,q={x,y,0};
  double inv=0,errx=0,erry=0;
  bool retry=false;
  #pragma unroll 1
  for(int i=0;i<12;i++){
   double c=s[i],d=s[12+i],t=relative(s,i,wave);
   double h=q.x*q.x+q.y*q.y,bb=v.z-c*(v.x*q.x+v.y*q.y),sq=bb*bb-c*c*h;
   double s2=1.-t*t*(1.-sq);
   if(!(sq>.00001&&bb>0.&&s2>.00001)){atomicExch(bad+b,1);return;}
   double ca=sqrt(sq),cb=sqrt(s2),L=c*h/(bb+ca);
   V P=q+v*L;
   V n={-c*P.x,-c*P.y,1-c*P.z};
   double k=cb-t*ca;
   V U=v*t+n*k;
   if(!(U.z>.07&&n.z>0.)){atomicExch(bad+b,1);return;}
   double dist=(d-P.z)/U.z,past=(1.-s[43])*d/U.z;
   tangent(dx,L,dist,c,t,k,v,U,n,1./ca,1./cb,i,face,gap,past);
   tangent(dy,L,dist,c,t,k,v,U,n,1./ca,1./cb,i,face,gap,past);
   steps[i]={P,U,L};
   q=P+U*dist;q.z=0.;v=U;
   if(i==face||i==gap){
    double det=dx.ts.x*dy.ts.y-dx.ts.y*dy.ts.x;
    if(!(fabs(det)>1e-7)){atomicExch(bad+b,1);return;}
    inv=1./det;
    V actual=i==face?P:q-U*past;
    errx=rx-actual.x;erry=ry-actual.y;
    if(errx*errx+erry*erry>1.e-23){
     if(attempt==it){atomicExch(bad+b,1);return;}
     x+=(dy.ts.y*errx-dy.ts.x*erry)*inv;
     y+=(dx.ts.x*erry-dx.ts.y*errx)*inv;
     retry=true;break;
    }
   }
  }
  if(retry)continue;
  if(!radii)for(int i=0;i<12;i++){
   V p=steps[i].P;
   rad[(12*b+i)*count+rid]=p.x*p.x+p.y*p.y;
  }
  if(radii){
   // Retrace just the extremum to get its forward tangent at the active cap.
   V u=inc;Tangent ax={{1,0,0},zero,zero},ay={{0,1,0},zero,zero};
   for(int i=0;i<=surf;i++){
    Step H=steps[i];V P=H.P;double c=s[i],t=relative(s,i,wave);
    V n={-c*P.x,-c*P.y,1-c*P.z};
    double ca=dot(u,n),cb=dot(H.U,n),dist=(s[i+12]-P.z)/H.U.z;
    tangent(ax,H.L,dist,c,t,cb-t*ca,u,H.U,n,1/ca,1/cb,i,surf,-1,0);
    tangent(ay,H.L,dist,c,t,cb-t*ca,u,H.U,n,1/ca,1/cb,i,surf,-1,0);
    u=H.U;
   }
   V p=steps[surf].P;
   dx.q.x=2*(p.x*ax.ts.x+p.y*ax.ts.y);dy.q.x=2*(p.x*ay.ts.x+p.y*ay.ts.y);
   q.x=p.x*p.x+p.y*p.y;
  }
  for(int ch=0;ch<(radii?1:2);ch++){
   double a=ch?dx.q.y:dx.q.x,b0=ch?dy.q.y:dy.q.x;
   V stopgrad={(dx.ts.y*b0-dy.ts.y*a)*inv,(dy.ts.x*a-dx.ts.x*b0)*inv,0.};
   out[ch]=(ch?q.y:q.x)-stopgrad.x*errx-stopgrad.y*erry;
   if(R>1)back(steps,inc,s,wave,face,gap,stopgrad,px,py,radii?2:ch,surf,out+ch,M);
  }
#ifdef R6_METER
  atomicAdd(meter+(radii?7:4),1ULL);
#endif
  return;
 }
}
