// A single physical glass-to-glass surface at slot 6 of the 16-slot chart.
// Independent 3-D intersections and reverse derivatives of OPD and log amplitude.
// Material path lengths are absolute segments, with no spurious air at the stop.
#ifdef __CUDACC__
#define WX __device__ inline
#else
#include <cmath>
using std::sqrt;
#define WX inline
#endif
namespace w5 {
struct V{
 double x,y,z;
 WX V operator+(V v)const{return{x+v.x,y+v.y,z+v.z};}
 WX V operator-(V v)const{return{x-v.x,y-v.y,z-v.z};}
 WX V operator*(double a)const{return{x*a,y*a,z*a};}
 WX double dot(V v)const{return x*v.x+y*v.y+z*v.z;}
};
struct T{V p,v;};
struct Step{V p,U;double L,ci,ct,k;};
WX int before(int i){return i==6?4:i-1;}
WX void tangent(T &t,double L,V N,V v,V U,double eta,double ci,double ct,double ck){
 V q=t.p+t.v*L;
 t.p=q-v*(N.dot(q)/ci);
 V w=t.v*eta-t.p*ck;
 t.v=w-N*(U.dot(w)/ct);
}
WX V sweep(const Step* s,V inc,const double* a,const double* n,const double* alpha,
    V bq,V bv,double bw,double bt,double* d,bool stop) {
 // d[c:16,t:16,radius,aux,px,py,n:8,alpha:8,chief_x,chief_y,xpl]
 for(int i=stop?6:15;i>=0;i=before(i)){
    int prev=before(i);
    V v=i?s[prev].U:inc;
    const Step &h=s[i];
    V N=V{0.,0.,1.}-h.p*a[i];
    double nm=i?n[prev]:1.,etam=nm/n[i];
    V bp=bq,bv0={0.,0.,0.};
    if(!(stop&&i==6)){
        d[16+i]-=bq.z;
        V pull=bv-h.U*(N.dot(bv)/h.ct);
        bp=bp-pull*(a[i]*h.k);
        d[i]-=h.k*h.p.dot(pull);
        bv0=pull*etam;
        double re=v.dot(pull)/n[i];
        if(!(i&1))d[36+i/2]-=etam*re;
        if(prev>=0 && !(prev&1))d[36+prev/2]+=re;
    }
    if(prev>=0 && !(prev&1)){
        d[36+prev/2]+=bw*h.L;
        d[44+prev/2]+=bt*h.L;
    }
    double q=(v.dot(bp)+bw*nm+bt*(i?alpha[prev]:0.))/h.ci;
    d[i]+=.5*q*h.p.dot(h.p);
    bq=bp-N*q;bv=bv0+bq*h.L;
 }
 return bq+inc*bw;
}
WX int one(const double* a,const double* n,const double* alpha,const double* chief,
 double sn,double co,double u,double v,double* out,long long* counter) {
 const double R=a[32],xg=R*u,yg=R*v;
 double x0=xg/a[35],y0=(yg-a[36]*sn/co)/a[35];
 const V inc{0.,sn,co};
 Step s[16];
 for(int rep=0;rep<13;rep++){
    if(counter)++counter[1];
    V q{x0,y0,0.},r=inc;
    T dx{{1.,0.,0.},{}},dy{{0.,1.,0.},{}};
    double det=0.,W=y0*sn,tau=0.,nm=1.,ab=0.;
    bool retry=false;
    for(int i=0;i<16;i++){
       if(i==5)continue;
       if(counter)++counter[2];
       const double c=a[i],m=n[i],e=nm/m,b=r.z-c*q.dot(r),z=q.z-.5*c*q.dot(q);
       double disc=b*b+2*c*z;
       if(!(disc>1.e-12) || (b<=0.&&c==0.))return 1;
       double ci=sqrt(disc),L=b>0.?-2*z/(b+ci):(b-ci)/c;
       V P=q+r*L,N=V{0.,0.,1.}-P*c;
       double d=1.-e*e*(1.-disc);
       if(!(d>1.e-12))return 2;
       double ct=sqrt(d),k=ct-e*ci;
       V U=r*e+N*k;
       if(!(U.z>.01))return 3;
       s[i]={P,U,L,ci,ct,k};
       if(i<=6){
          tangent(dx,L,N,r,U,e,ci,ct,c*k);
          tangent(dy,L,N,r,U,e,ci,ct,c*k);
       }

       if(i==6){
           double ex=xg-P.x,ey=yg-P.y;
           det=dx.p.x*dy.p.y-dy.p.x*dx.p.y;
           if(!(det>1.e-12 || det< -1.e-12))return 4;
           if(ex*ex+ey*ey>4.e-25){
              x0+=(ex*dy.p.y-ey*dy.p.x)/det;
              y0+=(ey*dx.p.x-ex*dx.p.y)/det;
              retry=true;break;
           }
       }
       q=P;q.z-=a[16+i];r=U;
       W+=L*nm;tau+=L*ab;nm=m;ab=alpha[i];
    }
    if(retry)continue;
    double t=-q.z/r.z;V Q=q+r*t;
    W+=t;
    V X{Q.x-chief[0],Q.y-chief[1],0.};
    double a0=X.dot(r),p=X.dot(X)-a0*a0,r2=a[39]*a[39]+chief[1]*chief[1];
    if(!(r2>p))return 6;
    double radius=sqrt(r2),u0=sqrt(r2-p),e=1.+a0/u0;
    V D=X*(1./u0)-r*e;
    for(int j=0;j<112;j++)out[j]=0.;
    out[0]=W-chief[4]-a0+p/(radius+u0);
    out[56]=-.5*tau;
    for(int mode=0;mode<2;++mode){
       double *g=out+56*mode+1;
       V bq{},bv{};double phase=mode?0.:1.,wt=mode?-.5:0.;
       if(!mode){
          g[52]=-D.x;g[53]=-D.y+(1./radius-1./u0)*chief[1];
          g[54]=(1./radius-1./u0)*a[39];
          bq=V{D.x,D.y,-(1.+D.x*r.x+D.y*r.y)/r.z};
          bv=bq*t-X*e;
       }
       V q0=sweep(s,inc,a,n,alpha,bq,bv,phase,wt,g,false);
       // Implicit launch gradient through the x,y target on the true stop.
       double hx=(dy.p.y*q0.x-dy.p.x*q0.y)/det;
       double hy=(dx.p.x*q0.y-dx.p.y*q0.x)/det;
       sweep(s,inc,a,n,alpha,V{-hx,-hy,0.},V{},0.,0.,g,true);
       g[32]=u*hx+v*hy;g[34]=R*hx;g[35]=R*hy;
    }
    if(counter)++counter[3];
    return 0;
 }
 return 5;
}
}
#ifdef __CUDACC__
extern "C" __global__ void w5propagate(int N,const double *a,const double *n,const double *alpha,const double *chief,
 const double *angles,const double *pupil,double *out,int *status) {
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=N*12)return;
 int i=k/N,f=i/3,w=i%3;
 status[k]=w5::one(a,n+16*w,alpha+16*w,chief+6*i,angles[2*f],angles[2*f+1],
        pupil[2*k],pupil[2*k+1],out+112*k,nullptr);
}
#else
static long long counters[4]={0,0,0,0};
extern "C" int w5trace(int N,const double *a,const double *n,const double *alpha,const double *chief,
 const double *angles,const double *pupil,double *out) {
 for(int i=0;i<12;i++)for(int j=0;j<N;j++){
    int k=i*N+j,f=i/3,w=i%3;
    ++counters[0];
    int v=w5::one(a,n+16*w,alpha+16*w,chief+6*i,angles[2*f],angles[2*f+1],
       pupil[2*k],pupil[2*k+1],out+112*k,counters);
    if(v)return v;
 }
 return 0;
}
extern "C" void w5count(long long *out){for(int i=0;i<4;i++)out[i]=counters[i];}
#endif

