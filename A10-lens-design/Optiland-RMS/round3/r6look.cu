// For every remaining position in turn, require this one glass to be real.
// All the other unassigned coordinates are shared continuous variables.
// One warp per (prefix, remaining position). Never sum these lower bounds.
DEV double rlookSum(double q){
    #pragma unroll
    for(int i=16;i;i>>=1)q+=__shfl_xor_sync(0xffffffff,q,i);
    return q;
}
KERNEL void rlookChoice(int pitch,int dep,int dim,int np,const int*dims,const double*d,
                         const double*Q,const int*path,const double*values,double*choice){
    int id=(threadIdx.x+blockDim.x*blockIdx.x)>>5,t=threadIdx.x&31;
    int p=id/(5-dep),slot=dep+1+id%(5-dep);
    if(p>=dim*np||values[p]>1.e35)return;
    int available=0;
    for(int j=dep+1;j<6;j++)if(dims[j]>1&&j!=slot)available|=1<<j;
    const double*H=Q+available*SN*SN;
    int n=4+3*dep,start=1+3*slot,m=t<n?t:0;
    double x=0.;
    if(!t)x=1.;
    else if(t<n){
        int j=(t-1)/3,sel=j==dep?p%dim:path[6*(p/dim)+j];
        x=d[3*(pitch*j+sel)+(t-1)%3];
    }
    double z=0.;
    for(int j=0;j<n;j++)z=fma(H[SN*m+j],__shfl_sync(0xffffffff,x,j),z);
    double zero=rlookSum(x*z);
    double a=2.*rlookSum(x*H[SN*m+start]);
    double b=2.*rlookSum(x*H[SN*m+start+1]);
    double c=2.*rlookSum(x*H[SN*m+start+2]);
    const double*Y=H+SN*start+start;
    double alt=SSINF;
    for(int k=t+1;k<dims[slot];k+=32){
        const double*g=d+3*(pitch*slot+k);
        double u=g[0],v=g[1],w=g[2];
        double f=u*(a+Y[0]*u+2.*(Y[1]*v+Y[2]*w))
                    +v*(b+Y[SN+1]*v+2.*Y[SN+2]*w)+w*(c+Y[2*SN+2]*w);
        alt=fmin(alt,zero+f);
    }
    #pragma unroll
    for(int i=16;i;i>>=1)alt=fmin(alt,__shfl_xor_sync(0xffffffff,alt,i));
    if(!t){choice[id*2]=zero;choice[id*2+1]=alt;}
}
// For a fixed change mask any real completion has cost at least
// the maximum over slot-wise bounds. Minimize that maximum over masks.
KERNEL void rlookCombine(int dep,int dim,int np,int lo,int hi,int must,const int*path,
                         const double*choice,SSChoice*rows,double*value){
    int p=threadIdx.x+blockDim.x*blockIdx.x;
    if(p>=dim*np||value[p]>1.e35)return;
    int k=5-dep,cnt=int(p%dim!=0);
    for(int i=0;i<dep;i++)cnt+=int(path[6*(p/dim)+i]!=0);
    int required=must>>(dep+1);
    const double*h=choice+2*k*p;
    double bound=SSINF;
    for(int s=0;s<(1<<k);s++){
        if((s&required)!=required||__popc(s)+cnt<lo||__popc(s)+cnt>hi)continue;
        double f=value[p];
        for(int j=0;j<k;j++)f=fmax(f,h[2*j+((s>>j)&1)]);
        bound=fmin(bound,f);
    }
    rows[p].cost=bound;value[p]=bound;
}
KERNEL void rlookParents(int np,int dep,const int*dims,int*path){
    int p=threadIdx.x+blockDim.x*blockIdx.x;
    if(p>=np)return;
    int q=p;
    for(int j=0;j<dep;j++){path[6*p+j]=q%dims[j];q/=dims[j];}
}
KERNEL void rlookAudit(int np,int dim,int total,const double*truth,const double*lo,double*diff){
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i>=total)return;
    int p=(i%np)*dim+(i/np)%dim;
    diff[i]=truth[i]<1.e35?lo[p]-truth[i]:-SSINF;
}
