
// Take the Schur complement for three hidden glasses in their own
// F,d,C coordinates (scaled pivots). This is a proposal, never a score.
KERNEL void ssProfile(const double*Q,const int*hidden,double price,double*P,double*check){
    if(blockIdx.x||threadIdx.x)return;
    double B[9][CS+9],r[9],pivot=1.e70;
    int col[9];
    for(int i=0;i<9;i++)col[i]=1+3*hidden[i/3]+i%3;
    for(int i=0;i<9;i++){
       int a=col[i];r[i]=1./sqrt(Q[a*(CS+1)]+price*cprior(a,a));
    }
    for(int i=0;i<9;i++){
       int a=col[i];
       for(int j=0;j<9;j++){
          int b=col[j];B[i][j]=r[i]*r[j]*(Q[CS*a+b]+price*cprior(a,b));
       }
       for(int j=0;j<CS;j++)B[i][9+j]=r[i]*Q[CS*a+j];
    }
    for(int i=0;i<9;i++){
       double d=B[i][i];pivot=fmin(pivot,d);
       if(!(d>1.e-15&&isfinite(d))){check[0]=-1.;return;}
       for(int j=i;j<CS+9;j++)B[i][j]/=d;
       for(int j=0;j<9;j++)if(j!=i){
          double f=B[j][i];
          for(int k=i;k<CS+9;k++)B[j][k]=fma(-f,B[i][k],B[j][k]);
       }
    }
    double worst=0.,sym=0.;
    for(int i=0;i<CS;i++)for(int j=0;j<CS;j++){
       double f=Q[i*CS+j];
       for(int k=0;k<9;k++)f=fma(-Q[i*CS+col[k]]*r[k],B[k][9+j],f);
       P[i*CS+j]=f;
       if(i>j){
         sym=fmax(sym,fabs(f-P[j*CS+i]));
         P[i*CS+j]=P[j*CS+i]=.5*(f+P[j*CS+i]);
       }
    }
    for(int i=0;i<9;i++)for(int j=0;j<CS;j++){
       int a=col[i];double diff=-Q[a*CS+j];
       for(int k=0;k<9;k++)diff=fma(r[k]*(Q[CS*a+col[k]]+price*cprior(a,col[k])),B[k][9+j],diff);
       worst=fmax(worst,fabs(diff)/(1.+fabs(Q[CS*a+j])));
    }
    check[0]=pivot;check[1]=worst;check[2]=sym;
    check[3]=Q[0]/625.;check[4]=P[0]/625.;
}
// Take only feasible catalogue endpoints. Report the ORIGINAL model
// value and the agreement with the conditioned three-variable contraction.
KERNEL void ssVerify(const double*Q,const double*z,const double*g,const int*id,
                     const double*base,const double*part,I n,double*out){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    id+=6*t;
    double d[CS]={1.},a=0.;int mask=0;
    for(int i=0;i<18;i++){
        double w=g[3*id[i/3]+i%3];d[i+1]=w-z[i+24];
        if(w!=base[24+i])mask|=1<<(i/3);
    }
    for(int i=0;i<CS;i++)a=fma(d[i],cd19(Q+i*CS,d),a);
    out[t*4]=a/625.;out[t*4+1]=fabs(a/625.-part[3*t]);out[t*4+2]=mask;out[t*4+3]=__popc(mask);
}

