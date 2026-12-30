
// One lens migrates to its final catalogue entry in each epoch.
// Compare two policies, easiest now versus hardest now, from an identical
// first replacement. Previously locked positions never drift.
extern "C" __global__ void npick(const double*z,const double*g,const int*use,I n,const int*nom,
      const double*Q,I rank,int*held,int*plan,double*cost){
   int b=blockIdx.x,p=b>>1,t=threadIdx.x;
   z+=b*64;held+=b*6;Q+=b*CS*CS;
   __shared__ int ids[6];
   __shared__ double penalty[6];
   for(int k=0;k<6;k++){
      double best=1.e98;int idx=-1;
      if(held[k]<0){
         int j=3*k+1;
         double M[9],l[3];
         for(int a=0;a<3;a++){
            l[a]=Q[j+a];
            for(int u=0;u<3;u++)M[3*a+u]=Q[(j+a)*CS+j+u];
         }
         for(int i=t;i<n;i+=blockDim.x)if(use[i]){
             double d[3];
             for(int u=0;u<3;u++)d[u]=g[3*i+u]-z[24+3*k+u];
             double a=2.*cd3(d,l);
             for(int u=0;u<3;u++)a+=d[u]*cd3(d,M+3*u);
             if(a<best){idx=i;best=a;}
         }
      }
      minblock(best,idx);
      if(!t){
         ids[k]=idx;
         penalty[k]=best;
         cost[b*6+k]=idx==-1?1.e50:best;
      }
      __syncthreads();
   }
   if(t)return;
   int sel=-1;
   for(int k=0;k<6;k++)if(held[k]<0&&(sel<0||((b&1)?penalty[k]>penalty[sel]:penalty[k]<penalty[sel])))sel=k;
   if(rank==0){sel=p%6;ids[sel]=nom[p];}
   plan[2*b]=sel;plan[2*b+1]=ids[sel];
   held[sel]=ids[sel];
}
// Conditional movement within the raw apparent material hull. The
// search evaluates all catalogue directions in a block and optimises
// the exact scalar displacement on the proposed segment analytically.
extern "C" __global__ void nmove(double*z,const double*g,const int*use,I n,const int*held,
       const int*plan,const double*Q,const double*S,const double*A,I left,I rounds,
       double radius,double scale,double*diag,int*choices,double*weights){
    int b=blockIdx.x,t=threadIdx.x,p=b>>1,sel=plan[2*b],target=plan[2*b+1];
    z+=64*b;held+=6*b;diag+=b*12;Q+=b*CS*CS;S+=b*RK*CS;A+=b*40*RC;
    __shared__ double y[CS],H[CS*CS],grad[CS],init[18],change[RK],wt,old;
    if(t<CS){
       y[t]=t&&((t-1)/3==sel)?(g[3*target+(t-1)%3]-z[23+t])/left:0.;
       if(!t)y[0]=1.;
    }
    if(t<18)init[t]=z[24+t];
    for(int i=t;i<CS*CS;i+=blockDim.x)H[i]=Q[i];
    __syncthreads();
    for(int it=0;it<=rounds*6;it++){
        int k=(it+p/6+left)%6,h=1+3*k;
        if(!it||it==rounds*6||held[k]<0){
           if(t<CS)grad[t]=cd19(H+t*CS,y);
           __syncthreads();
        }
        if(!it&&!t)old=cd19(grad,y);
        if(it==rounds*6)break;
        if(held[k]>=0){
           if(!t){choices[b*rounds*6+it]=held[k];weights[b*rounds*6+it]=0.;}
           __syncthreads();
           continue;
        }
        double best=1.e98;int m=-1;
        for(int j=t;j<n;j+=blockDim.x)if(use[j]){
           double d[3];
           for(int i=0;i<3;i++)d[i]=radius*(g[3*j+i]-init[3*k+i])-y[h+i];
           double l=cd3(grad+h,d),a=fmax(0.,cq3(H+CS*h+h,d));
           double f=fmin(1.,fmax(0.,-l/fmax(a,1.e-30)));
           double cost=f*(2.*l+f*a);
           if(cost<best){best=cost;m=j;}
        }
        minblock(best,m);
        if(!t){
           double d[3];
           for(int i=0;i<3;i++)d[i]=radius*(g[3*m+i]-init[3*k+i])-y[h+i];
           double l=cd3(grad+h,d),a=cq3(H+CS*h+h,d);
           double f=fmin(1.,fmax(0.,-l/fmax(1.e-30,a)));
           for(int i=0;i<3;i++)y[h+i]+=f*d[i];
           choices[b*rounds*6+it]=m;weights[b*rounds*6+it]=f;
        }
        __syncthreads();
    }
    if(t<RK)change[t]=cd19(S+t*CS,y);
    __syncthreads();
    if(!t){
       double e=cd19(y,grad),low=1.e90,slack=1.e90,norm=0.;
       for(int k=0;k<RX;k++)norm+=sqr(change[k]);
       for(int j=0;j<RA;j++)low=fmin(low,change[RX+j]);
       for(int i=0;i<40;i++){
          double s=A[i*RC];
          for(int k=0;k<18;k++)s=fma(y[k+1],A[i*RC+24+k],s);
          for(int k=0;k<RX;k++)s=fma(change[k],A[i*RC+1+k],s);
          slack=fmin(slack,s);
       }
       norm=sqrt(norm);
       wt=isfinite(norm+e)?fmin(1.,scale/fmax(norm,1.e-20)):0.;
       diag[0]=old/625.;diag[1]=e/625.;diag[2]=slack;diag[3]=low;
       diag[4]=norm;diag[5]=wt;diag[6]=sel;diag[7]=target;
       z[48]=.001;z[49]=0.;z[50]=p+p/15+1;z[51]=b&1;z[52]=wt;
    }
    __syncthreads();
    if(t<RX&&wt>0.)z[t+1]+=wt*step_scale(t+1)*change[t];
    if(t<18){
        int i=t/3,j=held[i];
        z[24+t]=(j>=0&&(i!=sel||left==1))?g[3*j+t%3]:init[t]+y[t+1];
    }
    if(t<6)z[42+t]=(t!=sel||left==1)?held[t]:-1.;
}

