// For every possible glass at the first slot, keep its own best pair
// from the exact lens-pair contractions. Preserve deterministic tie order.
KERNEL void rtProfile(const Pick*z,I n,Pick*out){
    int i=blockIdx.x,t=threadIdx.x;
    __shared__ Pick p[128];
    Pick best={1.e90,-1,-1};
    for(int j=t;j<n;j+=128){Pick x=z[n*i+j];if(beforeTri(x,best))best=x;}
    p[t]=best;
    __syncthreads();
    for(int i=64;i>0;i>>=1){
        if(t<i&&beforeTri(p[t+i],p[t]))p[t]=p[t+i];
        __syncthreads();
    }
    if(!t)out[i]=p[0];
}
// Arm one continues in the order found by the reference Schur model.
// The other selects after a fixed number of physical re-aimed trial steps.
KERNEL void rtPrune(const double*s,const double*c,I n,I take,I group,double*out,int*id,int*bad){
    if(threadIdx.x)return;
    for(int arm=0;arm<2;arm++){
        for(int j=0;j<take;j++){
            int k=-1;
            double cost=1.e80;
            for(int a=0;a<n;a++){
                bool used=false;
                for(int r=0;r<j;r++)used|=id[2*r+arm]==a;
                if(used||c[a*4+3]!=0.||!isfinite(c[4*a])||c[4*a]>1.e40)continue;
                double rank=arm?c[a*4]:double(a);
                if(rank<cost){k=a;cost=rank;}
            }
            if(k<0){atomicAdd(bad,1);return;}
            id[2*j+arm]=k;
            double*z=out+64*(2*j+arm);
            for(int i=0;i<64;i++)z[i]=s[64*k+i];
            z[50]=(n*group+k)*16.+1.;z[51]=arm;z[56]=z[57]=0.;
        }
    }
}
