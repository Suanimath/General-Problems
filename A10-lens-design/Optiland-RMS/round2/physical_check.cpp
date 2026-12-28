// Independent check on fixed physical surfaces, including a true cemented pair.
// Radius, thickness and the refractive indices come directly from the judge's prescription.
#include <cmath>
#include <algorithm>
using namespace std;
struct Vec {
 double x,y,z;
 Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
 Vec operator*(double a)const{return {x*a,y*a,z*a};}
 double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
};
extern "C" int shoot(int nf,int stop,int n,double theta,double aperture,const double *faces,const double *pupil,double *out) {
 double A=1.,B=0.,C=0.,D=1.,prev=1.;
 for(int i=0;i<stop;i++){
  const double *s=faces+6*i;
  const double p=s[0]*(s[3]-prev),l=s[1]/s[3];
  C-=p*A; D-=p*B; A+=l*C; B+=l*D; prev=s[3];
 }
 double h=tan(theta);
 auto walk=[&](double x,double y,int k,int last,Vec& dst,double& margin) {
  Vec pt{x,y,0.},v{0.,sin(theta),cos(theta)};
  double n0=1.;
  for(int j=0;j<=last;j++){
   const double *s=faces+6*j;
   double c=s[0],n1=s[2+k],t=n0/n1,b=v.z-c*v.dot(pt),a=pt.z-.5*c*pt.dot(pt);
   double disc=b*b+2*c*a;
   if(disc<=0)return false;
   // The preceding surface can precede the sphere center. Choose the
   // positive-normal root with the stable expression for each sign of b.
   double travel=b>0 ? -2*a/(b+sqrt(disc)) : (b-sqrt(disc))/c;
   if(j>0 && travel < -1.e-9)return false;
   pt=pt+v*travel;
   margin=min(margin,s[5]-hypot(pt.x,pt.y));
   if(last==stop&&j==stop){dst=pt;return true;}
   Vec N=Vec{0.,0.,1.}+pt*(-c);
   double proj=N.dot(v);
   Vec parallel=(v+N*(-proj))*t;
   double perp=1.-parallel.dot(parallel);
   if(perp<=0.)return false;
   v=parallel+N*sqrt(perp);
   if(v.z<=0.)return false;
   n0=n1;pt.z-=s[1];
  }
  dst=pt+v*(-pt.z/v.z);
  return true;
 };
 for(int j=0;j<n;j++){
  double a=pupil[2*j]*aperture,b=pupil[2*j+1]*aperture;
  for(int k=0;k<3;k++){
   double x=a/A,y=(b-B*h)/A;Vec s0{},sx{},sy{},p{};
   double err=0.;
   for(int step=0;step<9;step++){
    double dummy=1.e8;
    if(!walk(x,y,k,stop,s0,dummy))return 1;
    double rx=a-s0.x,ry=b-s0.y;
    err=hypot(rx,ry);if(err<2.e-12)break;
    double eps=2.e-6;
    if(!walk(x+eps,y,k,stop,sx,dummy)||!walk(x,y+eps,k,stop,sy,dummy))return 2;
    sx=sx+s0*(-1.);sy=sy+s0*(-1.);
    double det=sx.x*sy.y-sx.y*sy.x;
    if(abs(det)<1.e-20)return 3;
    x+=eps*(sy.y*rx-sy.x*ry)/det;
    y+=eps*(sx.x*ry-sx.y*rx)/det;
   }
   if(!(err<1.e-9))return 4;
   double clearance=1.e8;
   if(!walk(x,y,k,nf-1,p,clearance))return 5;
   double *o=out+4*(j+k*n);
   o[0]=p.x;o[1]=p.y;o[2]=clearance;o[3]=err;
  }
 }
 return 0;
}
