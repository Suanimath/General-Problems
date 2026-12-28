#include <cmath>
#include <algorithm>
using namespace std;
struct Ray{double x,y,u,v,w;};
extern "C" int signedCalc(double *z,double *glass,double *nodes,int N,int it,double *out,double *info){
 double c[12],d[12],n[3][13],r[12]={},A=1,B=0,C=0,D=1,a=0,b=0;
 // 1..5 air gap number, 6..17 curved stop, 0 reproduces initial run.
 int mode=(it/100)%100;
 double beta=1.-(it/10000)*.01;
 it%=100;
 int surf=mode>=6?mode-6:-1;
 int cut=surf>=0?surf:2*(mode?mode:3);
 int gap=surf>=0?-1:cut-1;
 double frac=gap>=0?z[23]/10:.5;
 const double efl=z[25],fnum=z[26];
 for(int k=0;k<3;k++){
 n[k][0]=1;
 for(int i=0;i<12;i++)n[k][i+1]=i%2?1:glass[i/2*3+k];
 }
 for(int i=0;i<12;i++){
 c[i]=z[i]*.01;d[i]=i<11?z[i+12]:0;
 double p=c[i]*(n[1][i+1]-n[1][i]);
 C-=p*A;D-=p*B;
 if(i==surf){a=A;b=B;}
 if(i==gap){a=A+C*d[i]*frac;b=B+D*d[i]*frac;}
 A+=C*d[i]/n[1][i+1]; B+=D*d[i]/n[1][i+1];
 }
 double scale=-efl*C;
 if(scale<.2||scale>4||a<.15)return 0;
 d[11]=-A/C+z[24]*.05;
 double ttl=0;
 for(int i=0;i<12;i++){c[i]/=scale;d[i]*=scale;ttl+=d[i];info[i]=c[i];info[i+12]=d[i];}
 double stop=a*efl/(2*fnum);
 info[24]=stop;info[25]=frac;
 int m=0,tidx=26;
 for(int field:{0,7,10,12,14}){
 double ang=field*M_PI/180,co=cos(ang),si=sin(ang),target=efl*tan(ang);
 int start=m;
 double mx=0,my=0,chief=0;
 for(int k=0;k<3;k++){
 auto trace=[&](Ray &q,int lo,int hi,bool measure){
  for(int i=lo;i<hi;i++){
   double h=q.x*q.x+q.y*q.y,s=q.w-c[i]*(q.x*q.u+q.y*q.v);
   double h2=s*s-c[i]*c[i]*h;
   if(h2<.001||s<0)return false;
   double cs=sqrt(h2),L=c[i]*h/(s+cs);
   double dz=L*q.w;
   q.x+=L*q.u;q.y+=L*q.v;
   if(measure)r[i]=max(r[i],q.x*q.x+q.y*q.y);
   double t=n[k][i]/n[k][i+1],g=1-t*t*(1-h2);
   if(g<.001)return false;
   double f=sqrt(g)-t*cs;
   q.u=t*q.u-f*c[i]*q.x;q.v=t*q.v-f*c[i]*q.y;
   q.w=t*q.w+f*(1-c[i]*L*q.w);
   if(q.w<.1)return false;
   double dist=(d[i]*(i==gap?frac:1)-dz)/q.w;
   q.x+=q.u*dist;q.y+=q.v*dist;
  }
  return true;
 };
 for(int j=0;j<N;j++){
 double px=stop*nodes[3*j],py=stop*nodes[3*j+1],wt=nodes[3*j+2]/3;
 double x=px/a,y=(py-b*scale*tan(ang))/a;
 Ray q;
 for(int l=0;l<=it;l++){
 q={x,y,0,si,co};
 if(!trace(q,0,cut,l==it))return 0;
 if(l<it){
  double L=0;
  if(surf>=0){
   double h=q.x*q.x+q.y*q.y,s=q.w-c[surf]*(q.x*q.u+q.y*q.v);
   double h2=s*s-c[surf]*c[surf]*h;
   if(h2<.001||s<0)return 0;
   L=c[surf]*h/(s+sqrt(h2));
  }
  x+=(px-q.x-L*q.u)/a;y+=(py-q.y-L*q.v)/a;
 }
 }
 if(gap>=0){q.x+=q.u*d[gap]*(1-frac)/q.w;q.y+=q.v*d[gap]*(1-frac)/q.w;}
 if(!trace(q,cut,12,true))return 0;
 if(j==N-4)info[tidx]=q.v;
 if(j==N-3){info[tidx]=abs(q.v-info[tidx]);tidx++;}
 if(j==N-2)info[tidx]=q.u;
 if(j==N-1){info[tidx]=abs(q.u-info[tidx]);tidx++;}
 if(k==1&&j==0)chief=q.y;mx+=wt*q.x;my+=wt*q.y;
 out[m++]=q.x;out[m++]=q.y;
 }
 }
 for(int i=start;i<m;i+=2){
 double w=sqrt(nodes[3*(((i-start)/2)%N)+2]/15);
 out[i]=out[i]*w;out[i+1]=(out[i+1]-my)*w;
 }
 if(beta!=1.)for(int i=start;i<start+2*N;i++){
  double u=(out[i]+out[i+2*N]+out[i+4*N])/3;
  for(int j=i;j<m;j+=2*N)out[j]=u+beta*(out[j]-u);
 }
 out[m++]=field?max(0.,abs(chief/target-1)-.0197):0.;
 }
 auto sag=[&](int i,double R){return c[i]*R*R/(1+sqrt(max(.0001,1-c[i]*c[i]*R*R)));};
 for(int i=0;i<12;i+=2)r[i]=r[i+1]=sqrt(max(r[i],r[i+1]))*1.00122+.0003;
 if(z[27]>0)r[6]=r[7]=r[8]=r[9]=max(r[7],r[8]);
 for(int i=0;i<12;i++){
 double R=i==11?r[i]:min(r[i],r[i+1]);
 out[m++]=d[i]-(i==11?10.00015:i%2?.0002:2.00015);
 out[m++]=i==11?1.:d[i]-sag(i,R)+sag(i+1,R)-(i%2?.0002:1.00045);
 out[m++]=.992-abs(c[i])*r[i];
 }
 out[m++]=gap<0?1.:frac*d[gap]-sag(gap,min(stop,r[gap]))-.00005;
 out[m++]=gap<0?1.:(1-frac)*d[gap]+sag(cut,min(stop,r[cut]))-.00005;
 out[m++]=79.9997-ttl;
 out[m++]=.4999-abs(frac-.5);
 out[m++]=scale-1;
 return m;
}
