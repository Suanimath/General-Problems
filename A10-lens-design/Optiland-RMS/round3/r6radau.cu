// Count the traced rim rays in the pupil integral. One sensor, same
// symmetric polynomial rule in each field and each colour. GPU FP64.
#define RGK extern "C" __global__
#define RGD __device__ __forceinline__
constexpr double rpi=3.141592653589793238462643383279502884;
RGD double poly(int n,double x,double &penultimate){
    double P=1.,Q=0.;
    for(int i=1;i<=n;i++){
       double prev=Q;Q=P;
       P=((2*i-1)*x*P-(i-1)*prev)/i;
    }
    penultimate=Q;
    return P-Q;
}
RGD double root(int n,int j,double&pm){
    // There are n-1 simple roots in (-1,1) of P_n-P_{n-1}. n <= 12 here.
    double a=-1.,b=-1.,u=poly(n,a,pm);
    for(int k=1;k<512;k++){
        b=-1.+k/256.;
        double q=poly(n,b,pm);
        if((u<0.&&q>=0.)||(u>0.&&q<=0.)){
            if(!j){
                for(int s=0;s<57;s++){
                    double m=(a+b)/2.,v=poly(n,m,pm);
                    if(v==0.){a=b=m;break;}
                    if((u<0.)==(v<0.))a=m;
                    else b=m;
                }
                double x=(a+b)*.5;poly(n,x,pm);return x;
            }
            --j;
        }
        a=b;u=q;
    }
    pm=0.;return -2.;
}
RGK void rings6(long long nr,long long na,long long rim,double*nodes){
   int i=threadIdx.x+blockDim.x*blockIdx.x;
   if(i>=nr*na+rim+2)return;
   double r=0.,a=0.,w=0.;
   int n=nr+1;
   if(i&&i<=nr*na){
      int k=i-1;double pm,x=root(n,k/na,pm);
      r=sqrt(.5*(1.+x));a=rpi*((k%na+.5)/na-.5);
      w=(1.+x)/(2.*n*n*pm*pm*na);
   }else if(i){
      int k=i-nr*na-1;
      r=1.;a=rpi*(double(k)/rim-.5);
      w=(k==0||k==rim?.5:1.)/(n*n*rim);
   }
   nodes[3*i]=r*cos(a);nodes[3*i+1]=r*sin(a);nodes[3*i+2]=w;
}
RGK void rule6(const double*P,long long N,long long rad,long long ang,double*report,int*bad){
    // Angular monomials checked in the marginal full azimuth.
    // Use the reflection that is exact for centred meridional fields.
    double re=0.,ae=0.,wt=1.,sw=0.;
    for(int k=0;k<N;k++){
        double w=P[3*k+2];
        if(k)wt=fmin(wt,w);
        sw+=w;
    }
    for(int p=0;p<=rad;p++){
       double y=0.;
       for(int k=0;k<N;k++){
           double x=P[3*k],z=P[3*k+1],r2=x*x+z*z,s=1.;
           for(int j=0;j<p;j++)s*=r2;
           y+=P[3*k+2]*s;
       }
       re=fmax(re,fabs(y-1./(p+1.)));
    }
    for(int m=1;m<=ang;m++){
       double y=0.;
       for(int k=1;k<N;k++){
           double phi=atan2(P[3*k],P[3*k+1]);
           y+=P[3*k+2]*cos(m*phi);
       }
       ae=fmax(ae,fabs(y));
    }
    report[0]=sw;report[1]=wt;report[2]=re;report[3]=ae;
    *bad=!(isfinite(sw)&&fabs(sw-1.)<5.e-12&&wt>=0.&&re<5.e-12&&ae<5.e-12);
}
RGK void pair6(long long b,long long arm,const double*seed,double*z){
    int i=blockIdx.x,t=threadIdx.x;
    // Same 42 real proposals in both arms, same penalties, same trials.
    double x=seed[i*64+t];
    if(t==51)x=arm;
    if(t==50)x=i;
    z[64*i+t]=x;
}
RGK void merge6(const double*x,const double*y,const double*u,const double*v,double*z,double*w){
    int i=blockIdx.x,t=threadIdx.x;
    z[128*i+t]=x[64*i+t];z[128*i+64+t]=y[64*i+t];
    if(t<4){w[8*i+t]=u[4*i+t];w[8*i+4+t]=v[4*i+t];}
}
RGK void error6(const double*x,const double*ref,int b,double*stats){
    if(threadIdx.x)return;
    double e=0.,maxe=0.,bias=0.;int n=0,feasible=0;
    for(int i=0;i<b;i++){
       if(x[4*i+3]||ref[4*i+3])continue;
       double d=(x[4*i+1]-ref[4*i+1])/625.;
       e+=d*d;bias+=d;maxe=fmax(maxe,fabs(d));n++;
       feasible+=ref[4*i+2]>=-1.e-7;
    }
    stats[0]=n;stats[1]=feasible;stats[2]=bias/fmax(1.,double(n));
    stats[3]=sqrt(e/fmax(1.,double(n)));stats[4]=maxe;
}
