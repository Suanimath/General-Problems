// Dual CPU/CUDA vector ray tracer; all distances are mm in physical space.
// z = 100*c0..2, t0/10, g/10, t1/10, 10*defocus, stop fraction, EFL-100.
#ifndef __CUDACC__
#include <cmath>
using namespace std;
#define DEV
#else
#define DEV __device__ __forceinline__
#endif
struct Ray {double x,y,l,m,n;};
DEV bool hit(const double c,const Ray q,double &s,double &ca) {
  double h=q.x*q.x+q.y*q.y,b=q.n-c*(q.x*q.l+q.y*q.m);
  double u=b*b-c*c*h;
  if (u<.00001||b<0.)return false;
  ca=sqrt(u);s=c*h/(b+ca);return true;
}
DEV bool pass(Ray &q,double c,double d,double nu,double &r2) {
  double s,ca;
  if(!hit(c,q,s,ca))return false;
  double ct2=1-nu*nu*(1-ca*ca);
  if(ct2<.00001)return false;
  double k=sqrt(ct2)-nu*ca, ds=s*q.n;
  q.x+=s*q.l;q.y+=s*q.m;
  r2=fmax(r2,q.x*q.x+q.y*q.y);
  q.l=nu*q.l-k*c*q.x;q.m=nu*q.m-k*c*q.y;q.n=nu*q.n+k*(1-c*ds);
  if(q.n<=.02)return false;
  s=(d-ds)/q.n;
  q.x+=s*q.l;q.y+=s*q.m;return true;
}
DEV double sag(double c,double r){return c*r*r/(1+sqrt(fmax(.00001,1-c*c*r*r)));}
#ifndef __CUDACC__
extern "C"
#endif
DEV int calc(const double *z,const double *glass,const double *nodes,int N,int slot,int it,double *out,double *info,double eps) {
  // slots 0..3 physical, 4 floating plane. Add 5 to tie a cemented surface.
  // 10 and 11 put a plane air stop at the convex front or rear vertex.
  // 15 and 16 do this for a cemented group.
  bool front=(slot==10||slot==15),back=(slot==11||slot==16),bond=(slot>=5&&slot<=8)||slot>=15;
  slot=front?0:(back?3:(slot%5));
  if(front)it=0;
  int cut=back?4:(slot==4?2:slot);
  double frac=slot==4?z[7]:1.,efl=100+z[8];
  double c[4]={z[0]*.01,z[1]*.01,(bond?z[1]:z[2])*.01,0.};
  double d[4]={z[3]*10,bond?0.:z[4]*10,z[5]*10,0.};
  double n[3][5],r[4]={},A=1.,B=0.,C=0.,D=1.,a=0.,b=0.,fc=0.;
  for(int k=0;k<3;k++){
    n[k][0]=n[k][4]=1;n[k][1]=glass[k];n[k][2]=bond?glass[k]:1.;n[k][3]=glass[3+k];
  }
  for(int i=0;i<4;i++){
    if((slot!=4&&i==cut)||(back&&i==3)){a=A;b=B;}
    if(i==3){if(A<.25||A>100.)return 0;c[3]=(C+1./efl)/(A*(1.-n[1][3]));d[3]=efl*A+.1*z[6];break;}
    double phi=c[i]*(n[1][i+1]-n[1][i]);
    C-=phi*A;D-=phi*B;double h=d[i]/n[1][i+1];
    if(slot==4&&i==1){a=A+frac*h*C;b=B+frac*h*D;}
    A+=h*C;B+=h*D;
  }
  if(fabs(a)<.15||efl<80||efl>120)return 0;
  for(int k=0;k<3;k+=2){
    double y=1.,u=0.;
    for(int i=0;i<4;i++){
      u-=c[i]*(n[k][i+1]-n[k][i])*y;
      if(i<3)y+=d[i]*u/n[k][i+1];
    }
    if(fabs(u)<1.e-5)return 0;
    fc+=(k==0?-1.:1.)*y/u;
  }
  double stop=fabs(a)*6.25;
  if(info) {
    for(int i=0;i<4;i++){info[i]=c[i];info[4+i]=d[i];}
    info[8]=stop;info[9]=efl;info[10]=fc;info[11]=frac;
  }
  int M=N*18;
  for(int fi=0;fi<3;fi++){
    double ang=fi*.0261799387799149437,sa=sin(ang),ca=cos(ang),ta=sa/ca,my=0.;
    int start=fi*N*6;
    for(int k=0;k<3;k++){
      for(int j=0;j<N;j++){
        double px=nodes[3*j]*stop,py=nodes[3*j+1]*stop;
        double x=px/a,y=(py-b*ta)/a;
        Ray q;
        for(int l=0;l<=it;l++){
          q={x,y,0.,sa,ca};
          for(int i=0;i<cut;i++){
            double h=(back&&i==3)?0.:((i==1&&slot==4)?d[i]*frac:d[i]),rr=0.;
            if(!pass(q,c[i],h,n[k][i]/n[k][i+1],rr))return 0;
            if(l==it)r[i]=fmax(r[i],rr);
          }
          if(l<it){
            double s=0.,cs;
            if(!back&&slot!=4&&!hit(c[slot],q,s,cs))return 0;
            x+=(px-q.x-s*q.l)/a;y+=(py-q.y-s*q.m)/a;
          }
        }
        if(slot==4){q.x+=d[1]*(1.-frac)*q.l/q.n;q.y+=d[1]*(1.-frac)*q.m/q.n;}
        if(back){q.x+=d[3]*q.l/q.n;q.y+=d[3]*q.m/q.n;}
        for(int i=cut;i<4;i++){
          if(!pass(q,c[i],d[i],n[k][i]/n[k][i+1],r[i]))return 0;
        }
        if(fi&&k==1&&j==0)out[M+fi-1]=fabs(q.y/(efl*ta)-1.)-.005+eps*.0001;
        my+=nodes[3*j+2]*q.y/3.;
        int ix=start+2*(k*N+j);out[ix]=q.x;out[ix+1]=q.y;
      }
    }
    for(int j=0;j<N;j++){
      double w=sqrt(nodes[3*j+2])/3.;
      for(int k=0;k<3;k++){
        int ix=start+2*(k*N+j);out[ix]*=w;out[ix+1]=(out[ix+1]-my)*w;
      }
    }
  }
  double r1=sqrt(fmax(r[0],r[1]))*1.001+eps*.1,r2=sqrt(fmax(r[2],r[3]))*1.001+eps*.1;
  if(bond)r1=r2=fmax(r1,r2);
  double h=fmin(r1,r2);
  if(info){info[12]=r1;info[13]=r2;}
  out[M+2]=(fabs(fc)-.10+eps*.1)*.1;
  out[M+3]=(fabs(z[8])+eps-1.)*.01;
  out[M+4]=(60.+eps-d[3])*.01;
  for(int l=0;l<2;l++){
    double rr=l?r2:r1;
    int j=2*l;
    out[M+5+j]=(2.+eps-d[j])*.02;out[M+6+j]=(1.+eps-d[j]+sag(c[j],rr)-sag(c[j+1],rr))*.02;
    out[M+9+l]=(fmax(fabs(c[j]),fabs(c[j+1]))*rr-.99999)*.1;
    double m=n[1][j+1],V=(m-1)/(glass[3*l]-glass[3*l+2]),wo=(glass[4-3*l]-1)/(glass[3-3*l]-glass[5-3*l]);
    double phi=(m-1)*(c[j]-c[j+1]+(m-1)*d[j]*c[j]*c[j+1]/m);
    out[M+11+l]=(V>wo?-phi:phi)+eps*1e-5;
    if(info)info[14+l]=phi;
  }
  out[M+13]=bond?-.1:(eps-d[1])*.02;out[M+14]=bond?-.1:(eps-d[1]+sag(c[1],h)-sag(c[2],h))*.02;
  out[M+15]=slot==4?(eps-frac*d[1]+fmax(0.,sag(c[1],fmin(r1,stop))))*.02:-.1;
  out[M+16]=slot==4?(eps-(1-frac)*d[1]-fmin(0.,sag(c[2],fmin(r2,stop))))*.02:-.1;
  if(front)out[M+15]=-c[0];
  if(back)out[M+15]=c[3];
  return M+17;
}
