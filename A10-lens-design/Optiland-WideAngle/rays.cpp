// Independent vector Snell tracer for physical surfaces. Aims all rays via
// the actual sphere/plane stop and integrates the eikonal from a plane wave.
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
struct Diff{V q,v;};
extern "C" int beam(int n,int stop,int count,double field,double radius,const double *face,const double *pupil,double *out,double *rim){
 // rows c, thickness, n_lambda, alpha, n_primary
 double A=1.,B=0.,C=0.,D=1.,n0=1.;
 for(int i=0;i<stop;i++){
  const double *u=face+5*i;
  double p=u[0]*(u[4]-n0);
  C-=p*A;D-=p*B;
  A+=C*u[1]/u[4];B+=D*u[1]/u[4];n0=u[4];
 }
 double si=sin(field),co=cos(field);
 for(int j=0;j<count;j++){
  double px=pupil[2*j]*radius,py=pupil[2*j+1]*radius;
  double x=px/A,y=(py-B*si/co)/A;
  bool done=false;
  for(int attempt=0;attempt<13;attempt++){
   Diff dx{{1,0,0},{0,0,0}},dy{{0,1,0},{0,0,0}};
   V q{x,y,0},v{0,si,co};
   double prev=1.,alpha=0.,opl=y*si,att=0.,err=0.,minL=1.e33;
   bool retry=false;
   double rhos[24];
   for(int i=0;i<n;i++){
    const double *f=face+5*i;
    double c=f[0],n1=f[2],eta=prev/n1;
    double a=q.z-.5*c*q.dot(q),b=v.z-c*q.dot(v);
    double disc=b*b+2*c*a;
    if(!(disc>1.e-12))return 1;
    double root=sqrt(disc);
    double L=b>0.?-2*a/(b+root):(b-root)/c;
    if(i>0)minL=min(minL,L);
    q=q+v*L;opl+=L*prev;att+=L*alpha;rhos[i]=q.x*q.x+q.y*q.y;
    V N=V{0.,0.,1.}-q*c;
    double cos0=N.dot(v),z2=1.-eta*eta*(1.-cos0*cos0);
    if(!(z2>1.e-12&&cos0>0.))return 2;
    double cos1=sqrt(z2),k=cos1-eta*cos0;
    V U=v*eta+N*k;
    if(!(U.z>.01))return 3;
    if(i<=stop){
     auto jac=[&](Diff &d){
      d.q=d.q+d.v*L;d.q=d.q-v*(N.dot(d.q)/cos0);
      d.v=d.v*eta-d.q*(c*k);
      d.v=d.v-N*(U.dot(d.v)/cos1);
     };jac(dx);jac(dy);
    }
    if(i==stop){
     double rx=px-q.x,ry=py-q.y;
     err=rx*rx+ry*ry;
     if(err>4.e-25){
      double det=dx.q.x*dy.q.y-dx.q.y*dy.q.x;
      if(abs(det)<1.e-12)return 4;
      x+=(dy.q.y*rx-dy.q.x*ry)/det;
      y+=(dx.q.x*ry-dx.q.y*rx)/det;
      retry=true;break;
     }
    }
    prev=n1;alpha=f[3];v=U;q.z-=f[1];
   }
   if(retry)continue;
   double L=-q.z/v.z;
   q=q+v*L;opl+=L*prev;att+=L*alpha;minL=min(minL,L);
   double *o=out+8*j;
   o[0]=q.x;o[1]=q.y;o[2]=v.x;o[3]=v.y;o[4]=opl;o[5]=exp(-.5*att);o[6]=minL;o[7]=sqrt(err);
   for(int i=0;i<n;i++)rim[i]=max(rim[i],rhos[i]);
   done=true;break;
  }
  if(!done)return 5;
 }
 return 0;
}
