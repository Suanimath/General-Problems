
// Take the Schur complement for two hidden glasses in their own
// F,d,C coordinates (scaled pivots). This is a proposal, never a score.
KERNEL void pcProfile(const double*Q,const int*hidden,double price,double*P,double*check){
    if(blockIdx.x||threadIdx.x)return;
    double B[6][CS+6],r[6],pivot=1.e70;
    int col[6];
    for(int i=0;i<6;i++)col[i]=1+3*hidden[i/3]+i%3;
    for(int i=0;i<6;i++){
       int a=col[i];r[i]=1./sqrt(Q[a*(CS+1)]+price*cprior(a,a));
    }
    for(int i=0;i<6;i++){
       int a=col[i];
       for(int j=0;j<6;j++){
          int b=col[j];B[i][j]=r[i]*r[j]*(Q[CS*a+b]+price*cprior(a,b));
       }
       for(int j=0;j<CS;j++)B[i][6+j]=r[i]*Q[CS*a+j];
    }
    for(int i=0;i<6;i++){
       double d=B[i][i];pivot=fmin(pivot,d);
       if(!(d>1.e-15&&isfinite(d))){check[0]=-1.;return;}
       for(int j=i;j<CS+6;j++)B[i][j]/=d;
       for(int j=0;j<6;j++)if(j!=i){
          double f=B[j][i];
          for(int k=i;k<CS+6;k++)B[j][k]=fma(-f,B[i][k],B[j][k]);
       }
    }
    double worst=0.,sym=0.;
    for(int i=0;i<CS;i++)for(int j=0;j<CS;j++){
       double f=Q[i*CS+j];
       for(int k=0;k<6;k++)f=fma(-Q[i*CS+col[k]]*r[k],B[k][6+j],f);
       P[i*CS+j]=f;
       if(i>j){
         sym=fmax(sym,fabs(f-P[j*CS+i]));
         P[i*CS+j]=P[j*CS+i]=.5*(f+P[j*CS+i]);
       }
    }
    for(int i=0;i<6;i++)for(int j=0;j<CS;j++){
       int a=col[i];double diff=-Q[a*CS+j];
       for(int k=0;k<6;k++)diff=fma(r[k]*(Q[CS*a+col[k]]+price*cprior(a,col[k])),B[k][6+j],diff);
       worst=fmax(worst,fabs(diff)/(1.+fabs(Q[CS*a+j])));
    }
    check[0]=pivot;check[1]=worst;check[2]=sym;
    check[3]=Q[0]/625.;check[4]=P[0]/625.;
}
// Recenter the homogeneous quadratic at one forced physical spectrum.
// V remains unchanged for the downstream finite reoptimization.
KERNEL void pcPin(const double*Q,const double*v,const double*base,int fixed,double*P){
    int t=threadIdx.x;
    __shared__ double y[CS];
    if(t<CS)y[t]=!t?1.:(t-1)/3==fixed?base[23+t]-v[23+t]:0.;
    __syncthreads();
    for(int j=t;j<CS*CS;j+=blockDim.x){
       int f=j/CS,k=j%CS;
       if(f&&k)P[j]=Q[j];
       else if(f||k)P[j]=cd19(Q+(f+k)*CS,y);
       else{
          double s=0.;
          for(int i=0;i<CS;i++)s=fma(y[i],cd19(Q+i*CS,y),s);
          P[j]=s;
       }
    }
}
KERNEL void pcBase(const double*Q,const int*open,const double*g,const double*v,
                   const double*base,const int*ids,int needed,double*bias,int*count){
   int t=threadIdx.x,i=blockIdx.x;
   __shared__ double d[CS],u[CS];
   if(t<CS){
       int k=(t-1)/3;
       d[t]=!t?1.:(k==open[0]||k==open[1])?0.:g[3*ids[6*i+k]+(t-1)%3]-v[23+t];
   }
   __syncthreads();
   if(t<CS)u[t]=cd19(Q+t*CS,d);
   __syncthreads();
   if(!t){
       int diff=0;
       for(int k=0;k<6;k++)if(k!=open[0]&&k!=open[1]){
           bool changed=false;
           for(int l=0;l<3;l++)if(g[3*ids[6*i+k]+l]!=base[24+3*k+l])changed=true;
           diff+=changed;
       }
       bias[7*i]=diff>=needed?cd19(d,u):1.e36;
       if(diff>=needed)atomicAdd(count,1);
   }
   if(t<6)bias[7*i+t+1]=2.*u[1+3*open[t/3]+t%3];
}
KERNEL void pcEdge(const double*Q,const int*open,const double*g,const double*v,
            const double*base,int n,const int*ok,int outside,int count,const double*bias,double*E,
            int*stats){
    int t=blockIdx.x*blockDim.x+threadIdx.x,p=blockIdx.y;
    int i=t/n,j=t%n;
    if(i>=n||(p!=2&&i>=count))return;
    int a=open[p==1],b=open[1],h=3*a+1;
    double w=1.e36,x[3],y[3];bool change=false;
    for(int l=0;l<3;l++){
       y[l]=g[3*j+l]-v[24+3*(p==2?b:a)+l];
       x[l]=g[3*i+l]-v[24+3*a+l];
       if(g[3*j+l]!=base[24+3*a+l])change=true;
    }
    if(p==2){
        w=0.;
        for(int l=0;l<3;l++)w=fma(2.*x[l],cd3(Q+(h+l)*CS+3*b+1,y),w);
    }else if(ok[j]&&(!outside||change)){
        w=p?0.:bias[i*7];
        if(!i)atomicAdd(stats+1+p,1);
        for(int l=0;l<3;l++)w=fma(y[l],bias[7*i+3*p+1+l]+cd3(Q+(h+l)*CS+h,y),w);
    }
    E[p*n*n+t]=w;
}
KERNEL void pcIds(const Pick*p,const int*open,const int*parents,int n,int*ids,double*cost,int*from){
    int t=threadIdx.x,i=blockIdx.x;
    if(t>=6)return;
    int a=p[i].left/n;
    ids[6*i+t]=t==open[0]?p[i].left%n:t==open[1]?p[i].right:parents[6*a+t];
    if(t==0){from[i]=a;cost[3*i]=p[i].cost/625.;}
}

