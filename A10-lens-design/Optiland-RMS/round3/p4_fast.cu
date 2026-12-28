// Chain from prepared geometry to the 25 original shape coordinates.
extern "C" __global__ void pchain(const double *s,const double *m,double *T,int B,int R,double h){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=B*R*45)return;
    int t=j/45,q=j%45,k=t%R;
    T[j]=!k?(q?0.:1.):(q?(s[47*t+q-1]-m[47*t+q-1])/(2.*h):0.);
}
extern "C" __global__ void pmech(const double *s,const double *T,const double *raw,
       const double *cfg,int N,int B,int r,double *slack,const int *bad){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=B*r)return;
    int j=idx%r,b=idx/r,M=N*30+12;
    double *g=slack+40*idx;
    if(bad[b]){for(int i=0;i<40;i++)g[i]=j?0.:-1.;return;}
    const double *S=s+b*r*47,*rad=raw+b*r*M+30*N;
    if(!j){mech0(S,rad,cfg,g);return;}
    const double *dp=T+idx*45+1,*q=rad+j*M;
    double rr[12],dr[12],total=0.;
    for(int i=0;i<12;i+=2){
        int a=i+(rad[i]<rad[i+1]);double v=sqrt(rad[a]);
        rr[i]=rr[i+1]=v*cfg[4]+cfg[5];
        dr[i]=dr[i+1]=.5*cfg[4]*q[a]/v;
    }
    for(int i=0;i<12;i++){
        int l=(i==11||rr[i]<=rr[i+1])?i:i+1;
        double R=rr[l],dR=dr[l];
        auto ds=[&](int k){
            double c=S[k],e=sqrt(fmax(.0001,1.-c*c*R*R));
            return (c*R*dR+dp[k]*R*R/(1.+e))/e;
        };
        g[3*i]=dp[12+i];
        g[3*i+1]=i==11?0.:dp[12+i]-ds(i)+ds(i+1);
        g[3*i+2]=-(S[i]>0?1.:-1.)*(dp[i]*rr[i]+S[i]*dr[i]);
        total+=dp[12+i];
    }
    g[36]=g[37]=g[39]=0.;g[38]=-total;
}


// Solve each scaled dual NNLS problem by projected coordinate minimization.
// A warp works on a 40-row system, all lanes stay active in each shfl.
extern "C" __global__ void pdual(const double*M,const double *z,double*out,int B,int cycles,double shift) {
    int lane=threadIdx.x,idx=blockIdx.x;
    if(idx>=B)return;
    __shared__ double mat[40*40],norm[40],lambda[40],b[40];
    for(int i=lane;i<40;i+=32){
        norm[i]=1./sqrt(fmax(1.e-20,shift+M[idx*1600+i*41]));
        b[i]=-z[idx*40+i]*norm[i];lambda[i]=0.;
    }
    __syncwarp();
    for(int i=lane;i<1600;i+=32){
        int a=i/40,k=i%40;
        mat[i]=(a==k)?1.:M[idx*1600+i]*norm[a]*norm[k];
    }
    __syncwarp();
    for(int t=0;t<cycles;t++){
        double sum=0.;
        for(int j=0;j<40;j++){
            int k=t%2?39-j:j;
            double d=fmax(-lambda[k],b[k]);
            __syncwarp();
            if(d!=0.){
                sum+=fabs(d);
                if(!lane)lambda[k]+=d;
                b[lane]-=d*mat[k*40+lane];
                if(lane<8)b[lane+32]-=d*mat[k*40+lane+32];
            }
            __syncwarp();
        }
        if(sum<1.e-11)break;
    }
    for(int i=lane;i<40;i+=32)out[40*idx+i]=lambda[i]*norm[i];
}

