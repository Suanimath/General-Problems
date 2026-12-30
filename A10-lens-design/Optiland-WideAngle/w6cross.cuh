
// Condition two additional positions on the three best-first glass slots.
// Initial parent costs may use a continuously profiled pair. Final costs
// always use five real glass IDs and the original fixed-contact Q.
KERNEL void pcProfile(const double*Q,const int*hidden,double rho,double*P,double*check){
   if(threadIdx.x||blockIdx.x)return;
   constexpr int K=12,M=MS+K;
   double a[K][M],r[K],piv=1.e60;
   int col[K];
   for(int i=0;i<K;i++){
       col[i]=1+6*hidden[i/6]+i%6;
       double d=Q[col[i]*(MS+1)];
       r[i]=1./sqrt(fmax(1.e-30,d));
   }
   for(int i=0;i<K;i++){
       for(int j=0;j<K;j++){
          double z=Q[col[i]*MS+col[j]]*r[i]*r[j];
          a[i][j]=z+(i/6==j/6?rho*(.85*z+.15*(i==j)):0.);
       }
       for(int h=0;h<MS;h++)a[i][K+h]=Q[col[i]*MS+h]*r[i];
   }
   #pragma unroll 1
   for(int i=0;i<K;i++){
       double d=a[i][i];piv=fmin(piv,d);
       if(!(d>1.e-16)){check[0]=-1.;return;}
       for(int j=i;j<M;j++)a[i][j]/=d;
       for(int l=0;l<K;l++)if(l!=i){
          double y=a[l][i];
          for(int j=i;j<M;j++)a[l][j]=fma(-y,a[i][j],a[l][j]);
       }
   }
   double sym=0.;
   for(int i=0;i<MS;i++)for(int j=0;j<MS;j++){
       double z=Q[i*MS+j];
       for(int l=0;l<K;l++)z-=Q[i*MS+col[l]]*r[l]*a[l][K+j];
       P[i*MS+j]=z;
       if(j<i){
           sym=fmax(sym,fabs(P[j*MS+i]-z));
           P[i*MS+j]=P[j*MS+i]=.5*(P[j*MS+i]+z);
       }
   }
   check[0]=piv;check[1]=sym;check[2]=P[0];check[3]=Q[0];
}
KERNEL void pcBase(const double*Q,const int*open,const double*D,int n,const int*ids,double*bias){
   int t=threadIdx.x,i=blockIdx.x;
   __shared__ double d[MS],u[MS];
   if(t<MS){
       int k=(t-1)/6;
       d[t]=!t?1.:(k==open[0]||k==open[1])?0.:D[6*(k*n+ids[5*i+k])+(t-1)%6];
   }
   __syncthreads();
   if(t<MS)u[t]=mul31(Q+t*MS,d);
   __syncthreads();
   if(!t)bias[13*i]=mul31(d,u);
   if(t<12)bias[13*i+t+1]=2.*u[1+6*open[t/6]+t%6];
}
KERNEL void pcEdge(const double*Q,const int*open,const double*D,int n,
            const int*ok,int outside,int count,const double*bias,double*E){
    int t=blockIdx.x*blockDim.x+threadIdx.x,p=blockIdx.y;
    int i=t/n,j=t%n;
    if(i>=n||(p!=2&&i>=count))return;
    int a=open[p==1],b=open[1],h=6*a+1;
    const double*y=D+6*(a*n+j);
    double w=1.e36;
    if(p==2){
        const double*x=D+6*(a*n+i),*z=D+6*(b*n+j);
        w=0.;
        for(int l=0;l<6;l++)w=fma(2.*x[l],inner6(Q+(h+l)*MS+6*b+1,z),w);
    }else if(ok[j]&&(!outside||inner6(y,y)>1.e-18)){
        w=p?0.:bias[i*13];
        for(int l=0;l<6;l++)w=fma(y[l],bias[13*i+6*p+1+l]+inner6(Q+(h+l)*MS+h,y),w);
    }
    E[p*n*n+t]=w;
}
KERNEL void pcIds(const Pick*p,const int*open,const int*parents,int n,int*ids,double*cost,int*from){
    int t=threadIdx.x,i=blockIdx.x;
    if(t>=5)return;
    int a=p[i].left/n;
    ids[5*i+t]=t==open[0]?p[i].left%n:t==open[1]?p[i].right:parents[5*a+t];
    if(t==0){from[i]=a;cost[i]=p[i].cost;}
}

