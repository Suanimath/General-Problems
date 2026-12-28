// Direct first variation of the vector Snell map, OPL, transmission, stop
// targeting and clear-ray heights. The 36 columns are curvature, spacing,
// stop radius/fraction and normalized pupil coordinates.
#include <cmath>
#include <algorithm>
using namespace std;
struct V{
 double x,y,z;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double a)const{return{x*a,y*a,z*a};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
};
struct T {V q,v,qstop;double dem;};
struct Step {V P,U,N;double L,dist,ca,cb,k;};
template<int M> int basic(int slot,int count,int rows,double field,const double *a,const double *n,const double *alpha,const double *pupil,double *out){
 int face=slot>=8?slot-8:-1,gap=slot>=8?-1:2*slot-1;
 const double radius=a[32],frac=a[33],A=a[35],B=a[36];
 double si=sin(field),co=cos(field);
 for(int j=0;j<count;j++){
  double px=pupil[2*j],py=pupil[2*j+1];
  double x=px*radius/A,y=(py*radius-B*si/co)/A;
  bool done=false;
  for(int attempt=0;attempt<13;attempt++){
   T dx{{1,0,0},{0,0,0},{},0},dy{{0,1,0},{0,0,0},{},0};
   V q{x,y,0},inc{0,si,co},v=inc;
   double prev=1.,aprev=0.,opl=y*si,att=0.;
   bool retry=false;Step step[16];double det=0.;
   for(int i=0;i<16;i++){
    double c=a[i],d=a[i+16],n1=n[i],eta=prev/n1;
    double h=q.dot(q),b=v.z-c*q.dot(v),disc=b*b-c*c*h;
    if(!(disc>1.e-12&&b>0.))return 1;
    double ca=sqrt(disc),L=c*h/(b+ca);
    V P=q+v*L,N=V{0.,0.,1.}-P*c;
    double z2=1.-eta*eta*(1.-disc);
    if(!(z2>1.e-12))return 2;
    double cb=sqrt(z2),k=cb-eta*ca;
    V U=v*eta+N*k;
    if(!(U.z>.01))return 3;
    double t=(d-P.z)/U.z,ts=(frac*d-P.z)/U.z;
    step[i]={P,U,N,L,t,ca,cb,k};
    opl+=L*prev+t*n1;att+=L*aprev+t*alpha[i];
    if(i<=max(face,gap)){
     auto jac=[&](T &u){
      V z=u.q+u.v*L;
      z=z-v*(N.dot(z)/ca);
      u.v=u.v*eta-z*(c*k);
      u.v=u.v-N*(U.dot(u.v)/cb);
      if(i==face)u.qstop=z;
      if(i==gap){V b=z+u.v*ts;u.qstop=b-U*(b.z/U.z);}
      u.q=z+u.v*t;u.q=u.q-U*(u.q.z/U.z);
     };jac(dx);jac(dy);
    }
    if(i==face||i==gap){
     V dest=(i==face)?P:P+U*ts;
     double rx=px*radius-dest.x,ry=py*radius-dest.y;
     det=dx.qstop.x*dy.qstop.y-dx.qstop.y*dy.qstop.x;
     if(abs(det)<1.e-12)return 4;
     if(rx*rx+ry*ry>4.e-25){
      x+=(dy.qstop.y*rx-dy.qstop.x*ry)/det;
      y+=(dx.qstop.x*ry-dx.qstop.y*rx)/det;
      retry=true;break;
     }
    }
    prev=n1;aprev=alpha[i];v=U;q=P+v*t;q.z=0.;
   }
   if(retry)continue;
   double *o=out+rows*(M+1)*j;
   o[0]=q.x;o[(M+1)]=q.y;o[2*(M+1)]=v.x;o[3*(M+1)]=v.y;o[4*(M+1)]=opl;o[5*(M+1)]=-.5*att;
   for(int i=0;i<rows-6;i++)o[(6+i)*(M+1)]=step[i].P.x*step[i].P.x+step[i].P.y*step[i].P.y;
   // Two independent launch perturbations, followed by 32 shape columns.
   double launches[2][22]{};V ds[2]{};
   for(int l=-2;l<M;l++){
    V dq{double(l==-2),double(l==-1),0},dv{},dst{};
    double dat=0.,dop=0.;double w[22]{};
    // The derivative of optical depth with respect to a bulk attenuation
    // coefficient is the actual glass path.  t ends at the following vertex
    // plane, then the signed next intersection L completes the chord.
    if constexpr (M==52) if(l>=44){
     const int i=2*(l-44);
     dat=step[i].dist+step[i+1].L;
    }
    if(l<32 || l>=36){
     // Columns are zero before their surface. Downstream translations
     // have a closed-form OPL derivative from Fermat's stationary action.
     int start=l<0?0:(l>=36?2*(l-36):l%16);
     for(int i=start;i<16;i++){
      auto& h=step[i];V P=h.P,N=h.N,U=h.U,v0=i?step[i-1].U:inc;
      double c=a[i],d=a[i+16],dc=double(l==i),dd=double(l==16+i);
      double nn=i?n[i-1]:1.,eta=nn/n[i];
      V p=dq+dv*h.L;
      double dL=(.5*dc*P.dot(P)-N.dot(p))/h.ca;
      p=p+v0*dL;
      double dnext=double(l>=36 && i==2*(l-36)),dprev=double(l>=36 && i==2*(l-36)+1);
      double deta=(dprev-eta*dnext)/n[i];
      dv=dv*eta+v0*deta-(p*c+P*dc)*h.k;
      dop+=dprev*h.L+dnext*h.dist;
      dv=dv-N*(U.dot(dv)/h.cb);
      if(i==face)dst=p;
      if(i==gap){
       V b=p+dv*((frac*d-P.z)/U.z);
       dst=b+U*((dd*frac-b.z)/U.z);
      }
      if(i<rows-6)w[6+i]=2.*(P.x*p.x+P.y*p.y);
      dq=p+dv*h.dist;
      double dt=(dd-dq.z)/U.z;
      dq=dq+U*dt;dq.z=0.;
      dat+=dL*(i?alpha[i-1]:0.)+dt*alpha[i];
      dop+=.5*dc*P.dot(P)*(nn*v0.z-n[i]*U.z)/N.z+dd*n[i]*U.z;
     }
    }
    w[0]=dq.x;w[1]=dq.y;w[2]=dv.x;w[3]=dv.y;w[4]=dop+v.dot(dq);w[5]=-.5*dat;
    if(l<0){
     ds[l+2]=dst;
     for(int h=0;h<rows;h++)launches[l+2][h]=w[h];
    }else{
     if(l==33&&gap>=0)dst=step[gap].U*(a[gap+16]/step[gap].U.z);
     double rx=(l==32?px:l==34?radius:0.)-dst.x;
     double ry=(l==32?py:l==35?radius:0.)-dst.y;
     double a1=(ds[1].y*rx-ds[1].x*ry)/det;
     double b1=(ds[0].x*ry-ds[0].y*rx)/det;
     for(int h=0;h<rows;h++)o[(M+1)*h+1+l]=w[h]+a1*launches[0][h]+b1*launches[1][h];
    }
   }
   done=true;break;
  }
  if(!done)return 5;
 }
 return 0;
}

// The second entry point adds one real-index variation per glass at the sampled wavelength.
extern "C" int slope(int slot,int count,int rows,double field,const double *a,const double *n,const double *alpha,const double *pupil,double *out){
 return basic<36>(slot,count,rows,field,a,n,alpha,pupil,out);
}
extern "C" int spectrum(int slot,int count,int rows,double field,const double *a,const double *n,const double *alpha,const double *pupil,double *out){
 return basic<44>(slot,count,rows,field,a,n,alpha,pupil,out);
}
extern "C" int attenuation(int slot,int count,int rows,double field,const double *a,const double *n,const double *alpha,const double *pupil,double *out){
 return basic<52>(slot,count,rows,field,a,n,alpha,pupil,out);
}
