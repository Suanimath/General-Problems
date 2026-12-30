// RMS R6: independent double-precision, direct physical rays.
// Source state is the exported lens, not a paraxial representation of its optimizer.
// Only the six-air-spaced, stop-on-glass class has been implemented here.
#define D __device__ __forceinline__
#define PI 3.1415926535897932384626433832795
using I=long long;
struct V{
 double x,y,z;
 D V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 D V operator*(double a)const{return {x*a,y*a,z*a};}
 D double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
};
struct Hit {double x,y,sx,sy,free,err,path,ok;};
D double sag(double c,double r){return c*r*r/(1.+sqrt(fmax(0.,1.-c*c*r*r)));}
D double fld(int f){return f==0?0.:(f==1?7.:(f==2?10.:(f==3?12.:14.)));}
// Physical representation [12*c,12*d,18*n,12*r,stop,Astop,Bstop,EFL,FNO,TTL].
extern "C" __global__ void setup(const double* raw,const double* n,double ap,I stop,double* s,I fromstate) {
 double A=1.,B=0.,C=0.,D0=1.,t=0.;
 if(!fromstate){
  for(int i=0;i<12;i++){
   s[i]=raw[3*i]==0.?0.:1./raw[3*i];
   s[i+12]=raw[3*i+1];s[i+42]=raw[3*i+2];
  }
  for(int i=0;i<18;i++)s[24+i]=n[i];
  s[54]=ap;
 }
 for(int i=0;i<12;i++){
  if(i==stop){s[55]=A;s[56]=B;}
  double m=s[25+3*(i/2)],p=s[i]*(m-1.)*((i%2)?-1.:1.);
  C-=A*p;D0-=B*p;t+=s[12+i];
  if(i<11){
   double d=s[12+i]/((i%2)?1.:m);
   A+=C*d;B+=D0*d;
  }
 }
 s[57]=-1./C;s[58]=s[55]*s[57]/(2.*s[54]);s[59]=t;
}
// Nodes are uniformly distributed in pupil area. We solve Legendre on the GPU.
extern "C" __global__ void nodes(I nr,I na,double off,double* xyw){
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k>=nr*na)return;
 double x=cos(PI*(k/na+.75)/(nr+.5)),dp=0.;
 for(int it=0;it<16;it++){
  double a=1.,b=0.;
  for(int j=1;j<=nr;j++){
   double g=b;b=a;a=((2.*j-1.)*x*b-(j-1.)*g)/j;
  }
  dp=nr*(x*a-b)/(x*x-1.);
  double r=a/dp;x-=r;if(fabs(r)<1.e-16)break;
 }
 double h=2.*PI*(k%na+off)/na,rad=sqrt(.5*(x+1.));
 xyw[3*k]=rad*cos(h);xyw[3*k+1]=rad*sin(h);
 xyw[3*k+2]=1./((1.-x*x)*dp*dp*na);
}
D bool trace(const double *s,int sw,V ray,double x,double y,int wave,bool partial,V &dst,Hit &o) {
 V pt={x,y,0.};
 double n0=1.,marg=1.e8,mind=1.e8;
 #pragma unroll 1
 for(int i=0;i<12;i++){
  double c=s[i],a=pt.z-.5*c*pt.dot(pt),b=ray.z-c*ray.dot(pt);
  double disc=b*b+2.*c*a;
  if(!(disc>0.))return false;
  double travel=b>0.?-2.*a/(b+sqrt(disc)):(b-sqrt(disc))/c;
  if(i)mind=fmin(mind,travel);
  pt=pt+ray*travel;
  if(partial&&i==sw){dst=pt;return true;}
  marg=fmin(marg,s[42+i]-sqrt(pt.x*pt.x+pt.y*pt.y));
  double n1=(i%2)?1.:s[24+3*(i/2)+wave],tau=n0/n1;
  V norm={-c*pt.x,-c*pt.y,1.-c*pt.z};
  V parallel=(ray+norm*(-norm.dot(ray)))*tau;
  double sq=1.-parallel.dot(parallel);
  if(!(norm.z>0.&&sq>0.))return false;
  ray=parallel+norm*sqrt(sq);
  if(!(ray.z>0.))return false;
  n0=n1;pt.z-=s[i+12];
 }
 double d=-pt.z/ray.z;
 dst=pt+ray*d;
 o.x=dst.x;o.y=dst.y;o.sx=ray.x/ray.z;o.sy=ray.y/ray.z;o.free=marg;o.path=fmin(d,mind);
 return isfinite(dst.x+dst.y);
}
extern "C" __global__ void raycheck(const double* s,const double* xyw,I sw,I ng,I nrim,I nf,double rscale,I full,Hit* hits){
 int j=blockIdx.x*blockDim.x+threadIdx.x,N=ng+nrim+1;
 if(j>=nf*3*N)return;
 int f=j/(3*N),wave=(j/N)%3,k=j%N;
 double deg=full?14.*f/(nf-1.):fld(f);
 double t=deg*PI/180.;
 double a=0.,b=0.;
 if(k<ng){a=xyw[3*k];b=xyw[3*k+1];}
 else if(k<ng+nrim){
  double h=2.*PI*(k-ng)/nrim;a=rscale*cos(h);b=rscale*sin(h);
 }
 a*=s[54];b*=s[54];
 double x=a/s[55],y=(b-s[56]*tan(t))/s[55];
 V inc={0.,sin(t),cos(t)},p,u,v;
 Hit out={0.,0.,0.,0.,-1.e8,1.e8,-1.e8,0.};
 hits[j]=out;
 for(int it=0;it<11;it++){
  if(!trace(s,sw,inc,x,y,wave,true,p,out))return;
  double rx=a-p.x,ry=b-p.y;
  out.err=sqrt(rx*rx+ry*ry);
  if(out.err<1.e-12)break;
  double e=2.e-6;
  if(!trace(s,sw,inc,x+e,y,wave,true,u,out)||!trace(s,sw,inc,x,y+e,wave,true,v,out))return;
  u=u+p*(-1.);v=v+p*(-1.);
  double det=u.x*v.y-u.y*v.x;
  if(!(fabs(det)>1.e-20))return;
  x+=e*(v.y*rx-v.x*ry)/det;
  y+=e*(u.x*ry-u.y*rx)/det;
 }
 if(!(out.err<1.e-10)||!trace(s,sw,inc,x,y,wave,false,p,out))return;
 out.ok=1.;hits[j]=out;
}
D double reduce(double a,int mode=0){
 __shared__ double mid[32];
 int t=threadIdx.x,l=t%32,b=t/32;
 #pragma unroll
 for(int k=16;k;k>>=1){
  double p=__shfl_xor_sync(0xffffffff,a,k);
  a=mode==0?a+p:(mode==1?fmin(a,p):fmax(a,p));
 }
 if(!l)mid[b]=a;
 __syncthreads();
 a=l<blockDim.x/32?mid[l]:(mode==0?0.:(mode==1?1.e100:-1.e100));
 __syncthreads();
 #pragma unroll
 for(int k=16;k;k>>=1){
  double p=__shfl_xor_sync(0xffffffff,a,k);
  a=mode==0?a+p:(mode==1?fmin(a,p):fmax(a,p));
 }
 return a;
}
// Means and least-squares focus from the same physical rays. No focus change in the reported score.
extern "C" __global__ void bundle(const double* s,const double* xyw,const Hit* hits,I ng,I nrim,I nf,I full,double* out){
 int b=blockIdx.x,t=threadIdx.x;
 int N=ng+nrim+1;
 const Hit *h=hits+b*N;
 double xp=0.,yp=0.,u=0.,v=0.,clear=1.e8,aim=0.,path=1.e8,fail=0.;
 for(int i=t;i<N;i+=blockDim.x){
  Hit j=h[i];clear=fmin(clear,j.free);aim=fmax(aim,j.err);path=fmin(path,j.path);fail+=1.-j.ok;
  if(i<ng){
   double w=xyw[3*i+2];
   xp+=w*j.x;yp+=w*j.y;u+=w*j.sx;v+=w*j.sy;
  }
 }
 xp=reduce(xp);yp=reduce(yp);u=reduce(u);v=reduce(v);
 double z=0.,ax=0.,ay=0.,bx=0.,by=0.;
 for(int i=t;i<ng;i+=blockDim.x){
  Hit j=h[i];double w=xyw[3*i+2],x=j.x-xp,y=j.y-yp,dx=j.sx-u,dy=j.sy-v;
  z+=w*(x*x+y*y);bx+=w*x*dx;by+=w*y*dy;ax+=w*dx*dx;ay+=w*dy*dy;
 }
 z=reduce(z);bx=reduce(bx);by=reduce(by);ax=reduce(ax);ay=reduce(ay);
 clear=reduce(clear,1);aim=reduce(aim,2);path=reduce(path,1);fail=reduce(fail);
 if(!t){
  double *p=out+b*14;
  p[0]=xp;p[1]=yp;p[2]=u;p[3]=v;
  p[4]=z;p[5]=bx;p[6]=by;p[7]=ax;p[8]=ay;
  p[9]=clear;p[10]=aim;p[11]=path;p[12]=fail;
  double deg=full?14.*(b/3)/(nf-1.):fld(b/3);
  p[13]=((b%3==1)&&(deg>0.))?fabs(h[N-1].y/(s[57]*tan(PI*deg/180.))-1.):0.;
 }
}
extern "C" __global__ void combine(const double* s,const double* q,I nf,I full,double known,double* out){
 double path=1.e8,aim=0.,margin=1.e8,fail=0.,dist=0.;
 for(int i=0;i<nf*3;i++){
  const double* p=q+i*14;
  margin=fmin(margin,p[9]);aim=fmax(aim,p[10]);path=fmin(path,p[11]);fail+=p[12];dist=fmax(dist,p[13]);
 }
 double mse=0.,ab=0.,aa=0.,res=0.,ast=0.,color=0.,common=0.,lateral=0.;
 for(int f=0;f<5;f++){
  int ii=full?int(fld(f)*(nf-1)/14.+.5):f;
  const double* p=q+42*ii;
  double x=0.,y=0.,u=0.,v=0.,E=0.,T=0.,L=0.,B=0.,A=0.,K=0.;
  for(int j=0;j<3;j++) {x+=p[14*j]/3.;y+=p[14*j+1]/3.;u+=p[14*j+2]/3.;v+=p[14*j+3]/3.;}
  for(int j=0;j<3;j++,p+=14){
   double dx=p[0]-x,dy=p[1]-y,du=p[2]-u,dv=p[3]-v;
   double b=p[5]+p[6],a=p[7]+p[8];
   E+=p[4];K+=dx*dx+dy*dy;
   ab+=b+dx*du+dy*dv;aa+=a+du*du+dv*dv;
   T+=p[5]*p[5]/p[7]+p[6]*p[6]/p[8];
   L+=b*b/a;B+=b;A+=a;
   if(f==4)out[21+j]=1000.*(-p[5]/p[7]+p[6]/p[8]);
  }
  double H=B*B/A;
  res+=E-T;ast+=T-L;color+=L-H;common+=H;lateral+=K;
  mse+=E+K;out[16+f]=1000.*sqrt((E+K)/3.);
 }
 double bound=fmax(10.-s[23],fmin(80.-s[59],-ab/aa));
 double cap=1.e8,edge=1.e8,sep=1.e8,center=1.e8;
 for(int i=0;i<12;i++){
  double ri=fmax(s[42+i],s[42+(i^1)]);
  cap=fmin(cap,1.-fabs(s[i])*ri);
  if(!(i%2)){center=fmin(center,s[12+i]);edge=fmin(edge,s[12+i]+sag(s[i+1],ri)-sag(s[i],ri));}
  double d=0.;
  for(int j=i+1;j<12;j++){
   d+=s[11+j];double r=fmin(ri,fmax(s[42+j],s[42+(j^1)]));
   sep=fmin(sep,d+fmin(0.,sag(s[j],r)-sag(s[i],r)));
  }
 }
 out[0]=mse/(15.*.025*.025);out[1]=out[0]-known;
 out[2]=bound;out[3]=(mse+bound*(2.*ab+bound*aa))/(15.*.025*.025);
 out[4]=fail;out[5]=margin;out[6]=path;out[7]=aim;out[8]=dist;
 out[9]=center;out[10]=edge;out[11]=cap;out[12]=sep;
 out[13]=s[57];out[14]=s[58];out[15]=s[59];
 out[24]=res/mse;out[25]=ast/mse;out[26]=color/mse;out[27]=common/mse;out[28]=lateral/mse;
 out[29]=(fail==0.&&margin>=-5.e-12&&path>=0.&&aim<1.e-9&&dist<=.02&&center>=2.&&edge>=1.&&cap>0.&&sep>=0.&&s[57]>=49.5&&s[57]<=50.5&&s[58]<=4.08&&s[58]>=3.92&&s[59]<=80.&&s[23]>=10.)?1.:0.;
 out[30]=s[23];out[31]=-ab/aa;
 // Bad edge cases are retained for diagnostics; missing rays cannot produce a small score.
 if(fail>0.||!isfinite(out[0])){out[0]=out[1]=out[3]=1.e80;out[29]=0.;}
 for(int j=0;j<32;j++)if(!isfinite(out[j])){out[j]=-1.e80;out[29]=0.;}
}
