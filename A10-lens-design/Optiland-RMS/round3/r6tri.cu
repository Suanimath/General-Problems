// Input in raw F,d,C coordinates. Force 3 changed spectra, with each
// simultaneous combination represented once for a given unordered triple.
#define KERNEL extern "C" __global__
#define DEV __device__ __forceinline__
struct Pick{double cost;int left,right;};
KERNEL void rtData(const double*Q,const int*o,const double*base,const double*g,const int*ok,I n,
                   double near,double far,double*V,double*solo,int*allow,double*stat){
   int t=blockIdx.x*blockDim.x+threadIdx.x;
   if(t>=3*n)return;
   int i=t/n,k=o[i],h=3*k+1,j=t%n;
   double d[3];
   for(int l=0;l<3;l++)V[3*t+l]=d[l]=g[3*j+l]-base[24+3*k+l];
   double r=matdist(d);
   bool good=ok[j]&&r>near*near&&r<far*far;
   allow[t]=good;
   solo[t]=2.*cd3(d,Q+h)+cq3(Q+h*CS+h,d);
   if(good)atomicAdd(stat+i,1.);
}
KERNEL void rtTable(const double*Q,const int*o,const double*V,const double*solo,const int*allow,
                       I n,double*E,double*stat){
   int t=blockIdx.x*blockDim.x+threadIdx.x,p=blockIdx.y;
   if(t>=n*n)return;
   int i=t/n,j=t%n,a=p==2?1:0,b=p==0?1:2;
   int h=1+3*o[a],f=1+3*o[b];
   double e=1.e36;
   if(allow[a*n+i]&&allow[b*n+j]){
      const double*x=V+3*(a*n+i),*y=V+3*(b*n+j);
      double v=0.;
      for(int l=0;l<3;l++)v=fma(x[l],cd3(Q+(h+l)*CS+f,y),v);
      e=2.*v+(p==0?Q[0]+solo[i]+solo[n+j]:p==1?solo[2*n+j]:0.);
   }
   E[n*n*p+t]=e;
   if(!p&&!t)stat[3]=stat[0]*stat[1]*stat[2];
}
KERNEL void rtRead(const double*Q,const double*base,const int*o,const Pick*u,
               const double*g,I n,int*which,double*stats){
   int i=blockIdx.x;
   if(threadIdx.x)return;
   int a[]={u[i].left/int(n),u[i].left%int(n),u[i].right};
   double y[CS]={};y[0]=1.;
   for(int k=0;k<6;k++)which[6*i+k]=int(base[42+k]);
   for(int k=0;k<3;k++){
      if(a[k]<0||a[k]>=n){stats[3*i]=1.e80;return;}
      which[6*i+o[k]]=a[k];
      for(int j=0;j<3;j++){
        int p=3*o[k]+j;
        y[p+1]=g[3*a[k]+j]-base[24+p];
      }
   }
   double v=0.;
   for(int j=0;j<CS;j++)v=fma(y[j],cd19(Q+j*CS,y),v);
   stats[3*i]=u[i].cost/625.;
   stats[3*i+1]=fabs(u[i].cost-v);
   stats[3*i+2]=i&&u[i].cost<u[i-1].cost?1.:0.;
}
KERNEL void rtMove(double*z,const double*g,const int*goal,const double*map,const double*Q,I left,double scale,double*report){
    int b=blockIdx.x,t=threadIdx.x;
    z+=b*64;goal+=(b>>1)*6;map+=b*RK*CS;Q+=b*CS*CS;report+=b*4;
    __shared__ double y[CS],d[RX],step;
    if(t<CS)y[t]=t?(g[3*goal[(t-1)/3]+(t-1)%3]-z[23+t])/left:1.;
    __syncthreads();
    if(t<RX)d[t]=cd19(map+CS*t,y);
    __syncthreads();
    if(!t){
        double w=0.,v=0.;
        for(int j=0;j<RX;j++)w=fma(d[j],d[j],w);
        for(int j=0;j<CS;j++)v=fma(y[j],cd19(Q+j*CS,y),v);
        step=isfinite(w+v)?fmin(1.,scale/sqrt(fmax(w,1.e-24))):0.;
        report[0]=Q[0]/625.;report[1]=v/625.;report[2]=sqrt(w);report[3]=step;
        z[48]=.0002;z[49]=0.;z[50]=b/2;z[51]=b&1;z[52]=step;
    }
    __syncthreads();
    if(t<RX&&step>0.)z[1+t]+=step*step_scale(t+1)*d[t];
    if(t<18)z[24+t]=left==1?g[3*goal[t/3]+t%3]:z[24+t]+y[1+t];
    if(t<6)z[42+t]=left==1?goal[t]:-1.;
}
