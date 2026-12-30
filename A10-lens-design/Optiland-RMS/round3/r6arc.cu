
// Contract forced choices into row & column 0, leaving only open slots in the table.
// Use original Q when scoring. Indices are bookkeeping until the last move.
KERNEL void arcFixed(const double*Q,const double*z,const double*g,const double*base,
                     const int*slots,const int*end,int how,double*v,double*QN,double*diag){
   __shared__ double y[CS];
   int t=threadIdx.x;
   if(t<CS){
      if(!t)y[0]=1.;
      else{
        int k=(t-1)/3;
        int j=(how==1)?end[k]:int(base[42+k]);
        if((t-1)%3==0)v[42+k]=j;
        y[t]=(k==slots[0]||k==slots[1]||k==slots[2])?0.:g[3*j+(t-1)%3]-z[23+t];
      }
   }
   __syncthreads();
   for(int j=t;j<CS*CS;j+=blockDim.x){
      int f=j/CS,b=j%CS;
      if(f&&b)QN[j]=Q[j];
      else if(f||b)QN[j]=cd19(Q+(f+b)*CS,y);
      else{
         double q=0.;
         for(int l=0;l<CS;l++)q=fma(y[l],cd19(Q+l*CS,y),q);
         QN[0]=q;diag[0]=q/625.;
      }
   }
}
// Select in GPU order; omit any exact return to the original, optionally require a
// minimum number of changed spectra and reject duplicate tuples across all groups.
KERNEL void arcAppend(const int*winner,const double*g,const double*base,I n,I skip,I mindiff,
                      I count,I offset,I strict,int*out,int*rank,int*stat){
    if(threadIdx.x||blockIdx.x)return;
    int f=0;
    for(int pass=0;pass<2;pass++){
       for(int i=skip;i<n&&f<count;i++){
          const int*id=winner+i*6;
          int diff=0;
          for(int l=0;l<6;l++){
             bool d=false;
             for(int m=0;m<3;m++)if(g[id[l]*3+m]!=base[24+3*l+m])d=true;
             diff+=d;
          }
          if(!diff||(pass==0&&diff<mindiff))continue;
          bool dupe=false;
          for(int k=(pass==0&&strict)?0:offset;k<offset+f&&!dupe;k++){
             bool same=true;
             for(int j=0;j<6;j++)if(id[j]!=out[k*6+j])same=false;
             dupe=same;
          }
          if(dupe)continue;
          for(int j=0;j<6;j++)out[(offset+f)*6+j]=id[j];
          rank[offset+f]=i;
          f++;
       }
       stat[pass]=f;
    }
}

