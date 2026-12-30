// Fixed six-lens problem with local gram Q. Continuous remainders may
// compensate assigned glasses. The original material in each slot has ID 0.
struct SSChoice {double cost;int id,pad;};
constexpr double SSINF=1.e45;
constexpr int SN=19;
DEV int ssAxis(int k,const int*order){
    return k?1+3*order[(k-1)/3]+(k-1)%3:0;
}
KERNEL void suffixCoords(int pitch,const int*order,const int*dims,const double*delta,
                  const double*Q,double*spectra,double*B,double*Q0){
    int a=threadIdx.x+blockIdx.x*blockDim.x;
    for(int j=a;j<pitch*6;j+=blockDim.x*gridDim.x){
        int i=j/pitch,r=j%pitch;
        if(r>=dims[i])continue;
        const double*h=delta+3*pitch*i;const double*z=delta+3*j;
        double f=z[0]-h[0],x=z[1]-h[1],c=z[2]-h[2];
        spectra[3*j]=x/.12;
        spectra[3*j+1]=(f-c)/.004;
        spectra[3*j+2]=(.3*f-x+.7*c)/.00025;
    }
    if(a>=SN*SN)return;
    // In the new coordinates the "unchanged" spectrum is exactly zero
    // even for virtual centers whose catalog base is unshifted.
    int i=a/SN,j=a%SN;
    int ii=ssAxis(i,order),jj=ssAxis(j,order);
    Q0[a]=.5*(Q[ii*SN+jj]+Q[jj*SN+ii]);
    double r=0.;
    if(!j)r=i?delta[3*pitch*((i-1)/3)+(i-1)%3]:1.;
    else if(i&&(i-1)/3==(j-1)/3){
        int k=(i-1)%3,p=(j-1)%3;
        r=p==0?.12:p==1?.004*(k==0?.7:k==1?0.:-.3):(k==1?0.:.00025);
    }
    B[a]=r;
}
// Simultaneous Schur complements on each subset. The original local
// material metric from cmetric is PSD before including regularization.
// Abort on unresolved pivots, rather than publishing a spurious bound.
KERNEL void suffixMatrices(const double*B,const double*Q0,double*all,double*stats,int*err){
    int mask=blockIdx.x,t=threadIdx.x;
    __shared__ double m[SN*SN],u[SN],cc[SN*SN];
    for(int a=t;a<SN*SN;a+=blockDim.x){
        int i=a/SN,j=a%SN;
        double v=0.;for(int k=0;k<SN;k++)v=fma(Q0[SN*i+k],B[SN*k+j],v);
        cc[a]=v;
    }
    __syncthreads();
    for(int a=t;a<SN*SN;a+=blockDim.x){
        int i=a/SN,j=a%SN;
        double v=0.;for(int k=0;k<SN;k++)v=fma(B[SN*k+i],cc[SN*k+j],v);
        m[a]=v;
    }
    __syncthreads();
    double minimum=1.e80,maximum=0.;
    for(int a=t;a<SN*SN;a+=blockDim.x){
        int i=a/SN,j=a%SN;
        cc[a]=.5*(m[a]+m[SN*j+i]);
    }
    __syncthreads();
    for(int i=18;i>0;i--){
        if(!((mask>>((i-1)/3))&1))continue;
        if(t<SN)u[t]=cc[SN*i+t];
        __syncthreads();
        double piv=u[i];
        if(!(piv>1.e-14&&isfinite(piv))){if(!t)atomicAdd(err,1);return;}
        maximum=fmax(maximum,piv);minimum=fmin(minimum,piv);
        for(int a=t;a<SN*SN;a+=blockDim.x){
            int j=a/SN,k=a%SN;
            double x=u[j<k?j:k]/piv;
            cc[a]=(j==i||k==i)?0.:fma(-x,u[j<k?k:j],cc[a]);
        }
        __syncthreads();
    }
    if(!t){
        stats[3*mask]=mask?minimum:0.;
        stats[3*mask+1]=maximum;
        stats[3*mask+2]=cc[0];
    }
    for(int a=t;a<SN*SN;a+=blockDim.x)all[mask*SN*SN+a]=cc[a];
}
// Set = -1 for a joint search, otherwise a bit-mask of exactly those
// positions that must change. Condition on all other suffix positions.
KERNEL void suffixScore(int pitch,int dep,int dim,int lo,int hi,int must,int set,int nparent,
                   const int*dims,const double*d,const double*Q,const int*path,
                   SSChoice*dst,double*value){
    int id=threadIdx.x+blockDim.x*blockIdx.x;
    if(id>=dim*nparent)return;
    const int*x=path+6*(id/dim);int sel=id%dim;
    int changed=0;double y[SN]={};y[0]=1.;
    for(int j=0;j<=dep;j++){
        int t=j==dep?sel:x[j];if(t)changed|=1<<j;
        for(int k=0;k<3;k++)y[3*j+k+1]=d[3*(j*pitch+t)+k];
    }
    int assigned=(2<<dep)-1,available=0;
    for(int j=dep+1;j<6;j++)if(dims[j]>1)available|=1<<j;
    bool good=(changed&must)==(assigned&must);
    if(set>=0)good=good&&changed==(set&assigned);
    int count=__popc(changed);
    good=good&&count+__popc(must&~assigned)<=hi&&count+__popc(available)>=lo;
    double best=SSINF;
    if(good){
        int free=available&(set<0?63:set);
        const double*H=Q+free*SN*SN;
        int n=4+3*dep;
        double a=0.;
        for(int j=0;j<n;j++){
            double m=0.;
            for(int k=0;k<n;k++)m=fma(H[j*SN+k],y[k],m);
            a=fma(y[j],m,a);
        }
        if(isfinite(a))best=a;
    }
    dst[id]=SSChoice{best,id,0};value[id]=best;
}
KERNEL void suffixMask(const int*dims,int lo,int hi,int must,int*sets,int*n){
    int a=0,total=0;
    for(int i=0;i<6;i++)if(dims[i]>1)a|=1<<i;
    for(int m=0;m<64;m++){
        int k=__popc(m);
        if((m&a)==m&&(must&m)==must&&k>=lo&&k<=hi)sets[total++]=m;
    }
    n[0]=total;
}
KERNEL void suffixMerge(const double*val,int n,SSChoice*dst){
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i<n)dst[i]=SSChoice{val[i],i,0};
}
KERNEL void suffixPaths(const SSChoice*sorted,const int*all,int*path,double*score){
    int i=threadIdx.x;
    SSChoice p=sorted[i];
    if(p.id<0){score[i]=SSINF;return;}
    for(int k=0;k<6;k++)path[6*i+k]=all[6*p.id+k];
    score[i]=p.cost;
}
