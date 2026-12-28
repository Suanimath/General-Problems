// Analytic geometric-optics gradients including implicit differentiation of the stop aim.
// s = [16 curvatures,16 distances,24 indices,stop radius, fraction,scale,A,B]
#define D __device__ __forceinline__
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
extern "C" __global__ void prepare(const double* Z,const double* G,int mode,int B,int dim,int R,double* S,double* T,int *bad,double efl,double fnum){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*R)return;
 int k=j%R,b=j/R;
 int face=mode>=8?mode-8:-1, gap=mode>=8?-1:2*mode-1;
 double *s=S+j*61;
 const double *z=Z+b*dim;
 double A=1,B0=0,C=0,D0=1,a=0,h=0;
 double frac=gap<0?.5:(z[31]+(k==32?2e-7:0.))/10;
 for(int i=0;i<8;i++){
  if(dim==57){
   double nd=20./(z[33+3*i]+(k==34+3*i?2e-7:0.));
   double t=(z[34+3*i]+(k==35+3*i?2e-7:0.))/50.;
   double w=(z[35+3*i]+(k==36+3*i?2e-7:0.))/1350.;
   s[32+3*i]=nd+(nd-1)*(w+.7*t);
   s[33+3*i]=nd;
   s[34+3*i]=nd+(nd-1)*(w-.3*t);
  }else for(int l=0;l<3;l++)s[32+3*i+l]=G[24*b+3*i+l];
 }
 for(int i=0;i<16;i++){
  double n=s[33+3*(i/2)];
  double c=.01*(z[i]+(k==i+1?2e-7:0.));
  double d=i==15?0:z[i+16]+(k==i+17?2e-7:0.);
  if(dim==57){c*=.65/(n-1);if(i%2==0)d*=n/1.65;}
  double p=c*(n-1)*(i%2?-1:1);
  C-=p*A;D0-=p*B0;
  if(i==face){a=A;h=B0;}
  if(i==gap){a=A+C*d*frac;h=B0+D0*d*frac;}
  A+=C*d/(i%2?1.:n);B0+=D0*d/(i%2?1.:n);
  s[i]=c;s[16+i]=d;
 }
 double scale=-efl*C;
 if(!(scale>=.2&&scale<=4.&&a>.12)){bad[b]=1;scale=1.;a=1.;C=-.02;}
 s[31]=-A/C+.05*(z[32]+(k==33?2e-7:0.));
 for(int i=0;i<16;i++){s[i]/=scale;s[i+16]*=scale;}
 s[56]=a*efl/(2*fnum);s[57]=frac;s[58]=scale;s[59]=a;s[60]=h*scale;
}
extern "C" __global__ void chain(const double* S,double* T,int BR,int R){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=BR*59)return;
 int t=j/59,q=j%59,k=t%R;
 T[j]=k==0?(q?0.:1.):(q?(S[61*t+q-1]-S[61*(t-k)+q-1])*5e6:0.);
}
D double relative(const double *s,int i,int wave){
 double n=s[32+3*(i/2)+wave];return (i&1)?n:1./n;
}
// Reverse Snell refraction via U = tau V + k N, U.U=1. Reverse cap intersection via Z=c(P.P)/2.
D void back(const Step *steps,V inc,const double *s,int wave,int face,int gap,V stopgrad,double px,double py,int channel,int surf,double *g,int M){
 V q={channel==0?1.:0.,channel==1?1.:0.,0.},u={0,0,0};
 double df=0.,dn=0.;
 #pragma unroll 1
 for(int i=15;i>=0;i--){
  Step H=steps[i];
  V P=H.P,U=H.U,V0=i?steps[i-1].U:inc;
  double c=s[i],d=s[16+i],tau=relative(s,i,wave);
  V N={-c*P.x,-c*P.y,1-c*P.z};
  V p=XY(q.x,q.y,U);
  u=u+p*((d-P.z)/U.z);
  double dd=-p.z;
  if(i==gap){
   V e=XY(stopgrad.x,stopgrad.y,U);
   u=u+e*((s[57]*d-P.z)/U.z);
   p=p+e;dd-=s[57]*e.z;df=-d*e.z;
  }
  if(i==face)p=p+stopgrad;
  if(i==surf){p.x+=2*P.x;p.y+=2*P.y;}
  const double ca=dot(V0,N),cb=dot(U,N);
  double k=cb-tau*ca;
  V w=u-U*(dot(u,N)/cb);
  dn+=dot(w,V0)*((i&1)?1.:-tau*tau);
  if((i&1)==0){
   g[(33+3*(i/2)+wave)*M]=dn;
   dn=0.;
  }
  p=p-w*(k*c);
  double gamma=dot(p,V0)/ca;
  g[(1+i)*M]=.5*gamma*dot(P,P)-k*dot(w,P);
  g[(17+i)*M]=dd;
  q=p-N*gamma;
  u=w*tau+q*H.L;
 }
 g[57*M]=-stopgrad.x*px-stopgrad.y*py;
 g[58*M]=df;
}
extern "C" __global__ void rays(const double* S,const double* nodes,int B,int R,int N,int mode,int it,int radii,
 double *Y,double *rad,const int *which,int *bad){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 int count=12*N,total=radii?16:count;
 if(j>=B*total)return;
 int b=j/total,surf=radii?j%16:-1;
 int rid=radii?which[j]:j%count;
 int field=rid/(N*3),wave=(rid/N)%3,pupil=rid%N;
 int face=mode>=8?mode-8:-1, gap=mode>=8?-1:2*mode-1;
 const double *s=S+61*(b*R);
 double theta=(field*10)*.017453292519943295;
 V inc={0.,sin(theta),cos(theta)};
 double px=nodes[3*pupil],py=nodes[3*pupil+1],rx=px*s[56],ry=py*s[56];
 double x=rx/s[59],y=(ry-s[60]*tan(theta))/s[59];
 int M=count*2+16;
 double *out=Y+b*(R>1?59:1)*M+(radii?2*count+surf:2*rid);
 if(bad[b])return;
 Step steps[16];
 V zero={0,0,0};
 for(int attempt=0;attempt<=it;attempt++){
  Tangent dx={{1,0,0},zero,zero},dy={{0,1,0},zero,zero};
  V v=inc,q={x,y,0};
  double inv=0,errx=0,erry=0;
  bool retry=false;
  #pragma unroll 1
  for(int i=0;i<16;i++){
   double c=s[i],d=s[16+i],t=relative(s,i,wave);
   double h=q.x*q.x+q.y*q.y,bb=v.z-c*(v.x*q.x+v.y*q.y),sq=bb*bb-c*c*h;
   double s2=1.-t*t*(1.-sq);
   if(!(sq>.00001&&bb>0.&&s2>.00001)){bad[b]=1;return;}
   double ca=sqrt(sq),cb=sqrt(s2),L=c*h/(bb+ca);
   V P=q+v*L;
   V n={-c*P.x,-c*P.y,1-c*P.z};
   double k=cb-t*ca;
   V U=v*t+n*k;
   if(!(U.z>.07)){bad[b]=1;return;}
   double dist=(d-P.z)/U.z,past=(1.-s[57])*d/U.z;
   tangent(dx,L,dist,c,t,k,v,U,n,1./ca,1./cb,i,face,gap,past);
   tangent(dy,L,dist,c,t,k,v,U,n,1./ca,1./cb,i,face,gap,past);
   steps[i]={P,U,L};
   q=P+U*dist;q.z=0.;v=U;
   if(i==face||i==gap){
    double det=dx.ts.x*dy.ts.y-dx.ts.y*dy.ts.x;
    if(!(fabs(det)>1e-7)){bad[b]=1;return;}
    inv=1./det;
    V actual=i==face?P:q-U*past;
    errx=rx-actual.x;erry=ry-actual.y;
    if(attempt<it&&errx*errx+erry*erry>1.e-24){
     x+=(dy.ts.y*errx-dy.ts.x*erry)*inv;
     y+=(dx.ts.x*erry-dx.ts.y*errx)*inv;
     retry=true;break;
    }
   }
  }
  if(retry)continue;
  if(!radii)for(int i=0;i<16;i++){
   V p=steps[i].P;
   rad[(16*b+i)*count+rid]=p.x*p.x+p.y*p.y;
  }
  if(radii){
   // Retrace just the extremum to get its forward tangent at the active cap.
   V u=inc;Tangent ax={{1,0,0},zero,zero},ay={{0,1,0},zero,zero};
   for(int i=0;i<=surf;i++){
    Step H=steps[i];V P=H.P;double c=s[i],t=relative(s,i,wave);
    V n={-c*P.x,-c*P.y,1-c*P.z};
    double ca=dot(u,n),cb=dot(H.U,n),dist=(s[i+16]-P.z)/H.U.z;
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
  return;
 }
}
// Shift and weight the spots by field and wavelength, for both values and derivatives.
extern "C" __global__ void center(const double* X,double* Y,const double* nodes,int B,int R,int N,const int *bad,double beta,double efl){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*R*4)return;
 int l=j/4,b=l/R,k=l%R,f=j%4;
 int M=N*24+16,W=N*24+57;
 const double *v=X+l*M+f*N*6;
 double *y=Y+l*W+f*(N*6+1);
 if(bad[b]){
  for(int i=0;i<=N*6;i++)y[i]=k?0:10.;
  return;
 }
 double mean=0.;
 for(int i=0;i<3*N;i++)mean+=v[2*i+1]*nodes[3*(i%N)+2]/3.;
 for(int i=0;i<2*N;i++){
  double w=sqrt(nodes[3*(i/2)+2]/12.);
  double g=(1.-beta)*(v[i]+v[i+2*N]+v[i+4*N])/3.-(i%2?mean:0.);
  for(int m=0;m<3;m++){
   int t=m*2*N+i;y[t]=w*(beta*v[t]+g);
  }
 }
 y[N*6]=0.;
 if(f){
  double target=efl*tan((f*10)*.017453292519943295);
  double err=X[(l-k)*M+f*N*6+2*N+1]/target-1.;
  if(fabs(err)>.0193)y[N*6]=k?(err>0?1.:-1.)*v[2*N+1]/target:fabs(err)-.0193;
 }
}
D double sag(double c,double R){return c*R*R/(1+sqrt(fmax(.0001,1-c*c*R*R)));}
D void penalty(const double *s,const double *r0,const double *delta,double step,int mode,double *y){
 int gap=mode>=8?-1:mode*2-1;
 double r[16],ttl=0;
 for(int i=0;i<16;i+=2)r[i]=r[i+1]=sqrt(fmax(0.,fmax(r0[i]+step*delta[i],r0[i+1]+step*delta[i+1])))*1.002+.001;
 for(int i=0;i<16;i++){
  double d=s[16+i];ttl+=d;
  double R=i==15?r[i]:fmin(r[i],r[i+1]);
  y[3*i]=.05*((i==15?12.006:i%2?.005:2.01)-d);
  y[3*i+1]=.05*(i==15?0:((i%2?.005:1.01)-d+sag(s[i],R)-sag(s[i+1],R)));
  y[3*i+2]=(fabs(s[i])*r[i]-.991);
 }
 double frac=s[57];
 y[48]=gap<0?0:.05*(sag(s[gap],fmin(s[56],r[gap]))-frac*s[16+gap]+.004);
 y[49]=gap<0?0:.05*(-sag(s[gap+1],fmin(s[56],r[gap+1]))-(1.-frac)*s[16+gap]+.004);
 y[50]=.05*(ttl-79.99);
 y[51]=.01*(fabs(frac-.5)-.498);
 y[52]=.000001*(s[58]-1.);
}
extern "C" __global__ void mech(const double *S,const double *X,double *Y,int B,int R,int N,int mode,const int *bad,double mu){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*R)return;
 int b=j/R,k=j%R,M=24*N+16,W=24*N+57;
 double *y=Y+(j+1)*W-53;
 if(bad[b]){
  for(int i=0;i<53;i++)y[i]=k?0:10.;
  return;
 }
 const double *r0=X+M*(j-k+1)-16;
 const double *dr=X+M*(j+1)-16;
 double dy[53],f[53];
 penalty(S+61*(j-k),r0,r0,0.,mode,f);
 if(k)penalty(S+61*j,r0,dr,2.e-7,mode,dy);
 for(int i=0;i<53;i++)y[i]=mu*(k?(dy[i]-f[i])*5.e6:f[i]);
}
