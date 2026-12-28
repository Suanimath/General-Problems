#include <cmath>
#include <algorithm>
using namespace std;
struct Ray{double x,y,u,v,w;};
extern "C" int calc(double *z,double *glass,double *nodes,int N,int it,double *out,double *info){
 double c[12],d[12],n[3][13],r[12]={},A=1,B=0,C=0,D=1,a=0,b=0;
 double frac=z[23]/10;
 for(int k=0;k<3;k++){
 n[k][0]=1;
 for(int i=0;i<12;i++)n[k][i+1]=i%2?1:glass[i/2*3+k];
 }
 for(int i=0;i<12;i++){
 c[i]=z[i]*.01;d[i]=i<11?z[i+12]:0;
 double p=c[i]*(n[1][i+1]-n[1][i]);
 C-=p*A;D-=p*B;
 if(i==5){a=A+C*d[i]*frac;b=B+D*d[i]*frac;}
 A+=C*d[i]/n[1][i+1]; B+=D*d[i]/n[1][i+1];
 }
 double scale=-49.56*C;
 if(scale<.2||scale>4||a<.15)return 0;
 d[11]=-A/C+z[24]*.05;
 double ttl=0;
 for(int i=0;i<12;i++){c[i]/=scale;d[i]*=scale;ttl+=d[i];info[i]=c[i];info[i+12]=d[i];}
 double stop=a*49.56/(2*4.074);
 info[24]=stop;info[25]=frac;
 int m=0;
 for(int field:{0,7,10,12,14}){
 double ang=field*M_PI/180,co=cos(ang),si=sin(ang),target=49.56*tan(ang);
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
   double dist=(d[i]*(i==5?frac:1)-dz)/q.w;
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
 if(!trace(q,0,6,l==it))return 0;
 x+=(px-q.x)/a;y+=(py-q.y)/a;
 }
 q.x+=q.u*d[5]*(1-frac)/q.w;q.y+=q.v*d[5]*(1-frac)/q.w;
 if(!trace(q,6,12,true))return 0;
 if(k==1&&j==0)chief=q.y;mx+=wt*q.x;my+=wt*q.y;
 out[m++]=q.x;out[m++]=q.y;
 }
 }
 for(int i=start;i<m;i+=2){
 double w=sqrt(nodes[3*(((i-start)/2)%N)+2]/15);
 out[i]=out[i]*w;out[i+1]=(out[i+1]-my)*w;
 }
 out[m++]=field?max(0.,abs(chief/target-1)-.0197):0.;
 }
 auto sag=[&](int i,double R){return c[i]*R*R/(1+sqrt(max(.0001,1-c[i]*c[i]*R*R)));};
 for(int i=0;i<12;i+=2)r[i]=r[i+1]=sqrt(max(r[i],r[i+1]))*1.006+.015;
 for(int i=0;i<12;i++){
 double R=i==11?r[i]:min(r[i],r[i+1]);
 out[m++]=.05*max(0.,(i==11?10.03:i%2?.005:2.005)-d[i]);
 out[m++]=.05*(i==11?0:max(0.,(i%2?.01:1.015)-d[i]+sag(i,R)-sag(i+1,R)));
 out[m++]=max(0.,abs(c[i])*r[i]-.975);
 }
 out[m++]=.05*max(0.,sag(5,r[5])-frac*d[5]+.01);
 out[m++]=.05*max(0.,-sag(6,r[6])-(1-frac)*d[5]+.01);
 out[m++]=.05*max(0.,ttl-79.94);
 out[m++]=.01*max(0.,abs(frac-.5)-.498);
 out[m++]=.000001*(scale-1);
 return m;
}
extern "C" void jac(double *z,double *g,double *p,int N,int it,double *out,double *info){
 int m=calc(z,g,p,N,it,out,info);
 if(!m)return;
 for(int i=0;i<25;i++){
 double old=z[i],h=2e-7*(1+abs(old));z[i]+=h;
 double *y=out+(i+1)*m;
 int ok=calc(z,g,p,N,it,y,info);
 for(int j=0;j<m;j++)y[j]=ok?(y[j]-out[j])/h:0;
 z[i]=old;
 }
}
