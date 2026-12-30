// Independent CUDA generator: use the F-line height and C-line dispersion
// ratio to scale the gap. An exact polynomial recovers rear thickness.
// Only optical state and fixed6 primitives are included from the solver.
#define FDEV __device__ __noinline__
#define KERN extern "C" __global__
__device__ double pow2sg(double t){return t*t;}
FDEV double evalsg(const double*p,int n,double t){
   double z=p[n];
   #pragma unroll 1
   for(int i=n-1;i>=0;i--)z=z*t+p[i];
   return z;
}
// Nonrecursive derivative subdivision on the compactified thickness
// interval [0,1]. Floating-point generator, not a real-root certificate.
FDEV int isolate4sg(const double*input,double*roots){
    double coeff[5][5]={},tmp[5],coeffmax=0.;
    int deg=4;
    while(deg>0&&input[deg]==0.)--deg;
    if(!deg)return 0;
    for(int k=0;k<=deg;k++)coeff[deg][k]=input[k];
    for(int j=deg-1;j>=1;j--)for(int k=0;k<=j;k++)
      coeff[j][k]=(k+1)*coeff[j+1][k+1];
    int n=0;
    #pragma unroll 1
    for(int j=1;j<=deg;j++){
       int nr=0;
       const double*p=coeff[j];
       coeffmax=0.;
       for(int k=0;k<=j;k++)coeffmax+=fabs(p[k]);
       if(!(coeffmax>1.e-28))return 0;
       double a=0.,u=p[0];
       if(fabs(u)<1.e-16*coeffmax)tmp[nr++]=a;
       #pragma unroll 1
       for(int h=0;h<=n&&nr<j;h++){
         double b=h==n?1.:roots[h],v=evalsg(p,j,b);
         if(u*v<0.){
           double x=a,y=b,z=u;
           #pragma unroll 1
           for(int l=0;l<49;l++){
             double t=.5*(x+y),q=evalsg(p,j,t);
             if(q*z<=0.)y=t;
             else{x=t;z=q;}
           }
           tmp[nr++]=.5*(x+y);
         }else if(fabs(v)<=1.e-14*coeffmax&&(nr==0||fabs(tmp[nr-1]-b)>1.e-10))
           tmp[nr++]=b;
         a=b;u=v;
       }
       n=nr;for(int k=0;k<n;k++)roots[k]=tmp[k];
    }
    return n;
}
struct PolyAx6{double a[2],h[3];};
struct Rear6{
 double p[3],h[3],b[3],c0,c1,l,u,r,v,t,gap;
 __device__ void first(double t1,double target,double power,const double*G){
    t=t1;
    double n=G[1];
    c0=(1.-target)*n/(t*(n-1.));c1=(c0-power/(n-1.))/target;
    for(int k=0;k<3;k++){
      h[k]=1.-c0*t*(G[k]-1.)/G[k];
      p[k]=(G[k]-1.)*(c0-c1*h[k]);
    }
 }
 __device__ double limit(const double*G)const{
    double q=(G[2]-1.)*(G[3]-G[5])/((G[0]-G[2])*(G[5]-1.));
    if(!(p[0]*p[2]>0.&&p[0]*(1.-q)<0.&&h[0]>0.))return -1.;
    return fabs(1.-q)*h[0]/(q*fabs(p[0]));
 }
 __device__ bool rear(const double*G,double g,double target){
    gap=g;
    for(int k=0;k<3;k++)b[k]=h[k]-g*p[k];
    double m=G[4];
    if(!(b[1]>.01&&target>.05&&g>0.))return false;
    double z=m*(target-b[1]);
    l=-p[1]/((m-1.)*b[1]);u=-z/((m-1.)*b[1]);
    r=-1./((m-1.)*target);v=-z/((m-1.)*target);
    return true;
 }
 __device__ PolyAx6 line(double m,int k)const{
    double y=-p[k]-(m-1.)*b[k]*l,z=-(m-1.)*b[k]*u;
    PolyAx6 P;
    P.a[0]=b[k]+z/m;
    P.a[1]=y/m;
    P.h[0]=-z-(m-1.)*v*P.a[0];
    P.h[1]=-y-(m-1.)*(r*P.a[0]+v*P.a[1]);
    P.h[2]=-(m-1.)*r*P.a[1];
    return P;
 }
 __device__ void state(double x,double f,double A,double*S)const{
    S[0]=c0/f;S[1]=c1/f;S[2]=(l+u/x)/f;S[3]=(r+v/x)/f;
    S[4]=t*f;S[5]=gap*f;S[6]=x*f;S[7]=A*f;S[8]=6.25;S[9]=f;
 }
};
FDEV int rearsg(const Rear6&z,const double*G,double delta,double minT,double*X){
   auto F=z.line(G[3],0),C=z.line(G[5],2);
   double q[5]={};
   for(int i=0;i<2;i++)for(int j=0;j<3;j++){
       q[1+i+j]+=F.a[i]*C.h[j]-C.a[i]*F.h[j];
   }
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)q[i+j]-=delta*F.h[i]*C.h[j];
   // Substitute x=minT+u/(1-u), multiply by (1-u)^4.
   double P[5]={};
   for(int i=0;i<5;i++){
      double a[5]={q[i],0.,0.,0.,0.};
      for(int k=0;k<4;k++){
         double d=k<i?minT:1.,e=k<i?1.-minT:-1.;
         for(int l=k+1;l>=0;l--)a[l]=d*a[l]+(l?e*a[l-1]:0.);
      }
      for(int l=0;l<5;l++)P[l]+=a[l];
   }
   double roots[5];
   int n=isolate4sg(P,roots),m=0;
   for(int j=0;j<n;j++)if(roots[j]>=0.&&roots[j]<1.-1.e-9)
      X[m++]=minT+roots[j]/(1.-roots[j]);
   return m;
}
// Positive 2-ring cubature, eliminate one common sensor offset. Units
// here are millimetres. All three wavelengths share a field centroid.
FDEV double screen6sg(double*S,const double*G,int slot,int&emitted){
   double aa=0.,bb=0.,cc=0.,R[4]={},step=1.e90,cl=1.;
   #pragma unroll 1
   for(int j=0;j<3;j++){
     double a=0.,b=0.,c=0.,y=0.,v=0.;
     #pragma unroll 1
     for(int w=0;w<3;w++)for(int k=0;k<4;k++){
       double t=(k&1)?.7886751345948129:.2113248654051871;
       double x=6.25*sqrt(.5*t),u[2],z[2];
       emitted++;
       if(!fixed6(S,G,slot,w,j*.026179938779914943,x,k<2?x:-x,u,z,R,step,cl))return 1.e75;
       z[1]-=S[9]*tan(j*.026179938779914943);
       a+=u[0]*u[0]+u[1]*u[1];b+=u[0]*z[0]+u[1]*z[1];
       c+=z[0]*z[0]+z[1]*z[1];y+=z[1];v+=u[1];
     }
     aa+=a-v*v/12.;bb+=b-y*v/12.;cc+=c-y*y/12.;
   }
   if(!(aa>0.&&cl>0.))return 1.e75;
   double t=fmax(-bb/aa,60.00001-S[7]);
   S[7]+=t;
   double m=(cc+t*(2.*bb+t*aa))/.0144;
   double a=fmax(R[0],R[1]),b=fmax(R[2],R[3]),r=fmin(a,b);
   for(int j=0;j<2;j++){
     double q=j?b:a;
     if(q*fmax(pow2sg(S[2*j]),pow2sg(S[2*j+1]))>=1.)return 1.e75;
     double edge=S[4+2*j]+sag6(S[1+2*j],q)-sag6(S[2*j],q);
     m+=pow2sg(fmin(edge-1.,0.));
   }
   m+=pow2sg(fmin(S[5]+sag6(S[2],r)-sag6(S[1],r),0.));
   return m;
}
__device__ double hseq6(int j,int base){
    double x=0.,v=1.;
    while(j){v/=base;x+=v*(j%base);j/=base;}
    return x;
}

// A chart per 6-vector of catalogue entries. Keep the base and expanded
// starts separate, then allow continuous optimization to leave either chart.
KERN void starts6sg(int start,int L,int count,const double*old,const double*orig,
       const double*glasses,double*Z,int*slot,double*ab,double*raw,int*meter){
   int row=start+blockIdx.x,t=threadIdx.x;
   int group=row/L,base=group/4,arm=group%4;
   bool wide=(arm&2),bound=(arm&1);
   const double*oldG=orig+6*base,*a=old+16*base,*G=glasses+6*row;
   const double f=100.99999998;
   const auto F=train6(a,oldG[0],oldG[3]),C=train6(a,oldG[2],oldG[5]),D=train6(a,oldG[1],oldG[4]);
   double target=(-F.a/F.c+C.a/C.c)/f,n=oldG[1],th=a[4]/f;
   double h0=1.-a[0]*a[4]*(n-1.)/n,p0=(n-1.)*(a[0]-a[1]*h0)*f;
   Rear6 basefront;basefront.first(th,h0,p0,oldG);
   double past=basefront.limit(oldG),seed=a[5]/f;
   int*cnt=meter+group*10;
   double win=1.e55,keep[16]={};
   int tests[10]={};
   #pragma unroll 1
   for(int l=t;l<count;l+=blockDim.x){
     tests[0]++;
     int id=l+(row%L)*541;
     double span=l==0?0.:(l%4==0?.04:l%4==1?.24:l%4==2?.6:1.);
     double h=wide?.92+.54*hseq6(id,2):h0+span*.395*(2.*hseq6(id,2)-1.);
     double p=p0*exp(span*1.4*(2.*hseq6(id,3)-1.));
     double thickness=th*exp(span*1.30*(2.*hseq6(id,5)-1.));
     double A=wide?1.001+.67*hseq6(id,7):D.a+span*.29*(2.*hseq6(id,7)-1.);
     if(h<=.025||thickness*f<=2.||A<.592)continue;
     Rear6 v;v.first(thickness,h,p,G);
     double mx=v.limit(G);
     double u=hseq6(id,11);
     double raw=seed*exp(3.5*span*(2.*u-1.));
     // The theory only supplies a proposal scale. Off-sign or irregular
     // charts revert to an unbounded gap rule rather than being discarded.
     bool apply=bound&&mx>0.&&past>0.;
     double ratio=span>.45?.002+.996*u:fmin(.998,raw/past);
     double gap=apply?mx*ratio:raw;
     if(mx>0.)tests[1]++;
     if(!v.rear(G,gap,A))continue;
     tests[2]++;
     double d=l==0?target:target+span*.00091*(2.*hseq6(id,13)-1.);
     d=fmax(-.09995/f,fmin(.09995/f,d));
     double X[5];int nr=rearsg(v,G,d,2.00001/f,X);
     tests[3]+=nr;
     #pragma unroll 1
     for(int k=0;k<nr;k++){
       double S[10];v.state(X[k],f,A,S);
       if(!(S[6]<4.99e4&&fabs(S[0])+fabs(S[1])+fabs(S[2])+fabs(S[3])<.78))continue;
       auto Lf=train6(S,G[0],G[3]),Lc=train6(S,G[2],G[5]),Ld=train6(S,G[1],G[4]);
       double BF=-Lf.a/Lf.c,BC=-Lc.a/Lc.c;
       double residual=fabs(BF-BC-d*f);
       if(!(residual<1.e-7&&fabs(-1./Ld.c-f)<1.e-7&&fabs(Ld.a-A)<1.e-9))continue;
       tests[4]++;
       double wC=(G[5]-1.)*(S[2]-S[3]+(G[5]-1.)/G[5]*S[2]*S[3]*S[6]);
       double d1=(G[2]-1.)/(G[0]-G[2]),d2=(G[5]-1.)/(G[3]-G[5]);
       bool domain=Lf.c<0.&&Lc.c<0.&&Lf.a>0.&&Lc.a>0.&&1.+d2*(1.-BC/BF)>0.
          &&((v.p[0]<0.&&v.p[2]<0.&&d1<=d2)||(v.p[0]>0.&&v.p[2]>0.&&d1>=d2&&wC<=0.));
       if(domain){
         tests[5]++;
         if(v.h[0]<-1.e-12||v.h[1]<-1.e-12||v.h[2]<-1.e-12||
            v.b[0]<-1.e-12||v.b[1]<-1.e-12||v.b[2]<-1.e-12||gap>mx+1.e-8)tests[6]++;
       }
       int use=S[0]<0.?0:10;
       tests[7]++;
       double merit=screen6sg(S,G,use,tests[8]);
       if(merit<1.e30)tests[9]++;
       if(merit<win){
          win=merit;keep[0]=merit;keep[1]=residual;keep[2]=A;keep[3]=BF-BC;
          keep[4]=gap*f;keep[5]=mx*f;keep[6]=S[6];keep[7]=use;keep[8]=1.;
          for(int r=0;r<3;r++){
             keep[9+r]=100.*S[r];keep[12+r]=.10*S[4+r];
          }
          keep[15]=10.*(S[7]-A*f);
       }
     }
   }
   for(int k=0;k<10;k++)atomicAdd(cnt+k,tests[k]);
   __shared__ double costs[128];__shared__ int who[128];
   costs[t]=win;who[t]=t;
   __syncthreads();
   for(int h=blockDim.x>>1;h>0;h>>=1){
      if(t<h&&costs[t+h]<costs[t]){costs[t]=costs[t+h];who[t]=who[t+h];}
      __syncthreads();
   }
   if(t==who[0]){
     for(int k=0;k<16;k++)raw[16*row+k]=keep[k];
     if(keep[8]){
       for(int k=0;k<7;k++)Z[row*9+k]=keep[9+k];
       Z[row*9+7]=.5;Z[row*9+8]=.99999998;
       slot[row]=(int)keep[7];ab[row]=keep[1];
     }else ab[row]=-2.;
   }
}
// No recomputation of the pilot screen, just run the same fallback for
// each policy if a nondegenerate rear root was not recovered.
KERN void common6sg(int N,int L,double*X,int*S){
   int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=N)return;
   if((b/L)%4){
     int src=4*L*(b/(4*L))+b%L;
     for(int k=0;k<9;k++)X[9*b+k]=X[9*src+k];
   }
   S[b]=10;
}

