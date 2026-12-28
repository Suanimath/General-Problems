// One bundle per thread. Trace, shared focus and inequality rows use the audited native code.
__device__ __constant__ double ls[9]={1.,1.,1.,4.,1.,3.,.1,.25,.6};
__device__ int col(int s,int a){
    if(a<=5)return a;
    if(a==6 && s==4)return 7;
    return 8;
}
extern "C" __global__ void eval4(const double*x,const double*G,const int*S,const double*P,
        int N,int B,int reps,double eps,double amin,double h,double*Y,double*W,double*A,int*status) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=B*reps)return;
    int b=k/reps,t=k%reps;
    int m=N*18+NC,s=S[b];
    double z[9];
    for(int i=0;i<9;i++)z[i]=x[b*9+i];
    int ci=col(s,t>0?t-1:0);
    for(int i=0;i<9;i++)if(t>0 && i==ci)z[i]+=h*ls[i];
    double*dest=Y+k*m;
    int got=trace(t==0?x+b*9:z,G+b*6,P,N,s,eps,amin,dest,t==0?A+b*32:nullptr,W+k*(m-NC),false);
    if(t==0 && got<0){A[b*32+22]=x[b*9];A[b*32+23]=z[0];A[b*32+24]=h;}
    if(got<1){
        for(int i=0;i<m;i++)dest[i]=0.;
        dest[0]=1.e10;
    }
    status[k]=got;
}
// r^T r, r^T J and J^T J using a block per upper triangle and design.
extern "C" __global__ void normal4(const double*Y,const int*status,double*H,int B,int reps,int M,double h){
    int b=blockIdx.x,t=threadIdx.x;
    if(b>=B)return;
    int q=reps*reps;
    for(int u=t;u<q;u+=blockDim.x){
        int a=u/reps,c=u%reps;
        if(a>c)continue;
        const double *p=Y+b*reps*M,*x=p+a*M,*y=p+c*M;
        const int *ok=status+b*reps;
        double dot=0.;
        if(ok[a]>0 && ok[c]>0){
            for(int k=0;k<M-NC;k++){
                double l=a?(x[k]-p[k])/h:p[k],r=c?(y[k]-p[k])/h:p[k];
                dot+=l*r;
            }
        }else if(!a&&!c)dot=1.e20;
        double *K=H+b*q;
        K[a*reps+c]=K[c*reps+a]=dot;
    }
}


extern "C" __global__ void trial4(const double*x,const int*S,const double*V,const int*status,
        const double*normal,double*T,double*lm,int B,int reps,int M,double h,double mu,double limit,
        double eps,int freeF,int frontBound,double cmax){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    const int s=S[b];
    const int p=6+(s==4)+freeF;
    const double *base=V+b*reps*M+M-NC,*v=normal+b*reps*reps;
    double H[NZ][NZ]={},g[NZ]={},A[NC*NZ],d[NZ]={};
    for(int i=0;i<p;i++){
        g[i]=v[i+1];
        for(int j=0;j<p;j++)H[i][j]=v[(i+1)*reps+1+j];
        const double *y=base+(i+1)*M;
        bool ok=status[b*reps+i+1]>0;
        for(int k=0;k<NC;k++)A[k*NZ+i]=ok?(y[k]-base[k])/h:0.;
    }
    // A curvature hold (for a negative-sag entrance) is explicit, no virtual stop.
    if(frontBound==2){
        for(int j=0;j<p;j++)H[0][j]=H[j][0]=0.;
        g[0]=0.;H[0][0]=1.;
        for(int j=0;j<NC;j++)A[j*NZ]=0.;
    }
    double damp=lm[b],longest=0.;
    bool ok=false;
    for(int pass=0;pass<8;pass++){
        ok=step(H,g,A,base,mu,damp,p,d);
        longest=0.;
        for(int j=0;j<p;j++)longest=max(longest,abs(d[j]));
        if(ok && longest<=limit*1.02)break;
        damp*=ok?min(12.,max(1.42,sqrt(longest/limit))):8.;
    }
    double *z=T+9*b;
    for(int j=0;j<9;j++)z[j]=x[9*b+j];
    if(ok && longest>1.e-12){
        double a=min(1.,limit/longest);
        for(int j=0;j<p;j++){
            int k=col(s,j);z[k]+=ls[k]*a*d[j];
        }
    }
    z[3]=max(z[3],.2+eps*.1);z[4]=max(z[4],eps*.1);z[5]=max(z[5],.2+eps*.1);
    z[7]=min(1.,max(z[7],0.));z[8]=min(1.-eps,max(-1.+eps,z[8]));
    if(s==10)z[0]=max(z[0],1.e-6);
    if(frontBound==1)z[0]=min(z[0],cmax);
    lm[b]=min(damp,1.e5);
}


extern "C" __global__ void accept4(double*x,const double*T,const double*V,const double*U,double*lm,
        int*acc,int B,int reps,int M,double mu){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    double a=cost(V+b*reps*M,M-NC,mu);
    double u=cost(U+b*M,M-NC,mu);
    if(u<a){
        for(int j=0;j<9;j++)x[9*b+j]=T[9*b+j];
        ++acc[b];
        lm[b]=max(1.e-6,lm[b]*.44);
    }else lm[b]=min(lm[b]*4.,1.e5);
}
extern "C" __global__ void final4(double*x,const double*Y,double*info,double*score,const int*acc,int B,int M,
        double mu,int steps,int reps){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    const double *y=Y+b*M;
    double *p=info+32*b;
    score[b]=cost(y,M-NC,mu);
    if(score[b]<1.e19)x[9*b+6]=10.*p[21];
    p[26]=dot(y,y,M-NC);
    p[27]=y[M-NC];
    for(int k=1;k<NC;k++)p[27]=min(p[27],y[M-NC+k]);
    p[28]=acc[b];p[29]=steps;p[30]=steps*(reps+1)+1;
}

