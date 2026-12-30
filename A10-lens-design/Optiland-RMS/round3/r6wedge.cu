// Anchor an individual material h in one selected slot, then allow
// every pair among the other five at full catalogue resolution.
KERNEL void rwBook(const double*base,const double*g,const int*use,I n,I slot,
       double lo,double hi,int*starts,int*count){
   if(threadIdx.x)return;
   int q=0;
   for(int i=0;i<n;i++){
       if(!use[i]||g[3*i+1]<lo||g[3*i+1]>hi)continue;
       bool diff=false;
       for(int j=0;j<3;j++)diff|=g[3*i+j]!=base[24+slot*3+j];
       if(diff)starts[q++]=i;
   }
   *count=q;
}
// Shift the entire material metric back to f4n5, including changes
// outside the three participating slots at the virtual point.
KERNEL void rwShift(const double*Q,const double*base,const double*z,double*M){
    double x[CS]={1.};
    for(int i=1;i<CS;i++)x[i]=base[23+i]-z[23+i];
    for(int k=threadIdx.x;k<CS*CS;k+=blockDim.x){
        int i=k/CS,j=k%CS;
        double v=0.;
        if(i&&j)v=Q[k];
        else if(i||j)v=cd19(Q+(i+j)*CS,x);
        else for(int u=0;u<CS;u++)v=fma(x[u],cd19(Q+u*CS,x),v);
        M[k]=v;
    }
}
// table = E[h,i] E[h,j] E[i,j], shared for every h in the support.
KERNEL void rwRows(const double*E,const int*pivots,const double*V,I n,I need,Pick*row){
    int t=threadIdx.x,i=blockIdx.x,l=blockIdx.y,k=pivots[l];
    double w=1.e37;int best=-1;
    bool di=V[3*(n+i)]!=0.||V[3*(n+i)+1]!=0.||V[3*(n+i)+2]!=0.;
    for(int j=t;j<n;j+=128){
        bool dj=V[3*(2*n+j)]!=0.||V[3*(2*n+j)+1]!=0.||V[3*(2*n+j)+2]!=0.;
        if(1+int(di)+int(dj)<need)continue;
        double x=E[n*n+k*n+j]+E[2*n*n+i*n+j];
        if(x<w){w=x;best=j;}
    }
    minblock(w,best);
    if(!t)row[l*n+i]=Pick{w+E[k*n+i],k*int(n)+i,best};
}
KERNEL void rwChoose(const double*base,const double*z,const double*g,const double*Q,
     const int*index,const double*values,I n,I per,I force,I take,int*dest,double*log,int*bad){
    if(threadIdx.x)return;
    // For the first 'force' slots take at most one optimum per driving glass.
    // For the rest permit another neighbour pair on previously used glasses.
    int arm=blockIdx.x;
    const int*members=index+6*arm*n;
    const double*score=values+3*arm*n;
    for(int l=0;l<take;l++){
        bool diverse=l<force;
        int best=-1;double m=1.e32;
        for(int i=0;i<n;i++){
            if(!(score[3*i]<m))continue;
            bool used=false;
            for(int j=0;j<l&&!used;j++){
                int prev=int(log[6*(2*j+arm)]);
                if(diverse&&prev%per==i%per)used=true;
                bool same=true;
                for(int p=0;p<6;++p)same&=members[6*prev+p]==members[6*i+p];
                used|=same;
            }
            if(!used){best=i;m=score[3*i];}
        }
        if(best<0){atomicAdd(bad,1);return;}
        int id=2*l+arm;
        double x[CS]={1.};int ch=0;
        for(int j=0;j<6;j++){
           int k=members[6*best+j];
           dest[6*id+j]=k;
           ch+=int(base[42+j])!=k;
           for(int b=0;b<3;b++)x[1+3*j+b]=g[3*k+b]-z[64*arm+24+3*j+b];
        }
        double f=0.;
        for(int j=0;j<CS;j++)f=fma(x[j],cd19(Q+arm*CS*CS+j*CS,x),f);
        double*row=log+6*id;
        row[0]=best;row[1]=m;row[2]=f/625.;row[3]=fabs(f-625.*m);row[4]=ch;row[5]=diverse;
        if(!isfinite(f)||row[3]>1.e-8)atomicAdd(bad,1);
    }
}

