// All 40 inequalities are admitted into a multi-right-hand-side principal
// pivot computation. The pivot column is evaluated at the announced move
// or at zero. The resulting local affine map has 19 RHS, including offsets.
// Compare in paired adjacent threads at the same forced first substitution.
extern "C" __global__ void cfree(const double*U,const double*A,double reg,const int*bad,
     double*S,double*diag,const double*z,const double*g,const int*plan,I left,int*signature){
    int b=blockIdx.x,t=threadIdx.x;
    constexpr int M=CNUM+CS;
    U+=b*RC*RC;A+=b*CNUM*RC;S+=b*RK*CS;z+=b*STRIDE;diag+=b*8;
    signature+=b*(CNUM+2);
    __shared__ double h[RX][2*RX],norm[CNUM],a[RX],r[M],v[CNUM],J[RX][M],Q[CNUM][M],test[CS];
    __shared__ int active[CNUM],p,ok,nit;
    if(!t){ok=bad[b]==0;nit=0;}
    if(t<RX)a[t]=rsqrt(fmax(1.e-30,U[(1+t)*(RC+1)]+reg));
    if(t<CS){
        double f=t?0.:1.;
        if(left>0&&(b&1)&&t&&(t-1)/3==plan[2*b])
            f=(g[3*plan[2*b+1]+(t-1)%3]-z[23+t])/left;
        if(left<0&&(b&1)&&t)
            f=(g[3*plan[(b>>1)*6+(t-1)/3]+(t-1)%3]-z[23+t])/(-left);
        test[t]=f;
    }
    __syncthreads();
    for(int i=t;i<RX*2*RX;i+=blockDim.x){
       int k=i/(2*RX),j=i%(2*RX);
       h[k][j]=j<RX?(U[(k+1)*RC+j+1]+(k==j?reg:0.))*a[k]*a[j]:double(k+RX==j);
    }
    __syncthreads();
    #pragma unroll 1
    for(int k=0;k<RX;k++){
       if(t<RX)v[t]=h[t][k];
       if(t<2*RX)r[t]=h[k][t];
       __syncthreads();
       double d=fmax(v[k],1.e-18);
       if(!t&&!(v[k]>1.e-18))ok=0;
       for(int i=t;i<RX*2*RX;i+=blockDim.x){
           int l=i/(2*RX),j=i%(2*RX);
           double w=r[j]/d;
           h[l][j]=l==k?w:fma(-v[l],w,h[l][j]);
       }
       __syncthreads();
    }
    for(int i=t;i<RX*RX;i+=blockDim.x){
        int l=i/RX,j=i%RX;
        h[l][j]=.5*(h[l][RX+j]+h[j][RX+l])*a[l]*a[j];
    }
    __syncthreads();
    // J = [H^-1 A_x^T | -H^-1 W_x^T (r,W_n)].
    for(int i=t;i<RX*M;i+=blockDim.x){
       int k=i/M,j=i%M;
       double s=0.;
       for(int l=0;l<RX;l++)s=fma(h[k][l],j<CNUM?A[j*RC+1+l]:-U[ci(j-CNUM)*RC+1+l],s);
       J[k][j]=s;
    }
    __syncthreads();
    for(int i=t;i<CNUM*M;i+=blockDim.x){
       int k=i/M,j=i%M;
       double s=j<CNUM?0.:A[RC*k+ci(j-CNUM)];
       for(int l=0;l<RX;l++)s=fma(A[RC*k+1+l],J[l][j],s);
       Q[k][j]=s;
       if(k==j){norm[k]=rsqrt(fmax(1.e-24,s));active[k]=0;}
    }
    __syncthreads();
    for(int i=t;i<CNUM*M;i+=blockDim.x){
       int k=i/M,j=i%M;
       Q[k][j]=Q[k][j]*norm[k]*(j<CNUM?norm[j]:1.)+(k==j?2.e-14:0.);
    }
    __syncthreads();
    #pragma unroll 1
    for(int it=0;it<80;it++){
       if(!t){
          p=-1;
          for(int k=0;k<CNUM;k++){
             double d=0.;
             for(int j=0;j<CS;j++)d=fma(Q[k][CNUM+j],test[j],d);
             if(d<-1.e-12&&Q[k][k]>1.e-16){p=k;active[k]^=1;nit++;break;}
          }
       }
       __syncthreads();
       int l=p;if(l<0)break;
       if(t<M)r[t]=Q[l][t];
       if(t<CNUM)v[t]=Q[t][l];
       __syncthreads();
       double inv=1./r[l];
       for(int i=t;i<CNUM*M;i+=blockDim.x){
          int k=i/M,j=i%M;
          Q[k][j]=k==l?(j==l?inv:-r[j]*inv):(j==l?v[k]*inv:fma(-r[j],v[k]*inv,Q[k][j]));
       }
       __syncthreads();
    }
    if(!t&&nit==80)ok=0;
    __syncthreads();
    for(int i=t;i<RK*CS;i+=blockDim.x){
        int k=i/CS,j=i%CS;
        double d=0.;
        if(k<RX){
           d=J[k][CNUM+j];
           for(int l=0;l<CNUM;l++)if(active[l])d=fma(J[k][l]*norm[l],Q[l][CNUM+j],d);
        }else if(active[k-RX])d=norm[k-RX]*Q[k-RX][CNUM+j];
        S[i]=ok?d:0.;
    }
    if(t<CNUM)signature[t]=active[t];
    __syncthreads();
    double u=0.,den=0.,lo=0.;
    for(int i=t;i<RK*CS;i+=blockDim.x){
        int k=i/CS,j=i%CS;
        if(k<RX){
           double h0=U[(k+1)*RC+ci(j)],d=h0+reg*S[i];
           for(int l=0;l<RX;l++)d=fma(U[(k+1)*RC+l+1],S[l*CS+j],d);
           for(int l=0;l<CNUM;l++)d=fma(-A[RC*l+1+k],S[(RX+l)*CS+j],d);
           u+=d*d;den+=h0*h0;
        }else if(active[k-RX]){
           double d=A[RC*(k-RX)+ci(j)];
           for(int l=0;l<RX;l++)d=fma(A[RC*(k-RX)+1+l],S[l*CS+j],d);
           lo+=d*d;
        }
    }
    u=sumblock(u);lo=sumblock(lo);den=sumblock(den);
    if(t<RK){
       double q=0.;
       for(int j=0;j<CS;j++)q=fma(S[t*CS+j],test[j],q);
       if(t<RX)a[t]=q;else v[t-RX]=q;
    }
    __syncthreads();
    if(!t){
       double mins=1.e60,minm=1.e60,gap=0.;
       int count=0;
       for(int k=0;k<CNUM;k++){
          double s=0.;
          for(int j=0;j<CS;j++)s=fma(A[k*RC+ci(j)],test[j],s);
          for(int j=0;j<RX;j++)s=fma(A[k*RC+j+1],a[j],s);
          mins=fmin(s,mins);gap=fmax(gap,fabs(s*v[k]));
          if(active[k]){count++;minm=fmin(minm,v[k]);}
       }
       signature[CNUM]=count;signature[CNUM+1]=nit;
       diag[0]=1-ok;diag[1]=sqrt(u/fmax(1.,den));diag[2]=sqrt(lo);diag[3]=U[0]/625.;
       diag[4]=mins;diag[5]=count?minm:0.;diag[6]=gap;diag[7]=count;
    }
}
