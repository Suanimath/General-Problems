// A single physical prefix is shared because all changes are downstream
// of the stop. Pilot inputs are the converged starts computed by rfStart.
constexpr int RP=12,RPW=14;
extern "C" __global__ void rpCache(const double*s,const double*launch,XState*prefix,int*bad){
    int i=threadIdx.x;if(i>=24)return;
    const double*r=launch+4*i;
    XState p={{r[0],r[1],0.},{0.,r[2],r[3]}};
    for(int j=0;j<6;j++){
        XStep h;
        if(!xStep(p,s[j],j%2?1.:s[24+3*(j/2)+i/8],s[12+j],h,j>0)){
            atomicAdd(bad,1);return;
        }
    }
    prefix[i]=p;
}
D void rpSub(const double*s,double*f,const double*g,int i,int j){
    for(int h=0;h<60;h++)f[h]=s[h];
    for(int k=3;k<=4;k++){
        int u=k==3?i:j;
        double n=s[25+3*k],m=g[3*u+1],r=(n-1.)/(m-1.);
        f[2*k]*=r;f[2*k+1]*=r;f[12+2*k]*=m/n;
        for(int w=0;w<3;w++)f[24+3*k+w]=g[3*u+w];
    }
}
__device__ __noinline__ bool rpStart(O6Transfer&S,const double*f,const double*launch,
                                    const XState*prefix,int k){
    // Four blue-red pairs on opposite tangential edges, two axial F-C
    // and three same-colour differences, followed by three single rays.
    const int u[RP]={3,4,5,6,0,1,3,11,19,7,13,22};
    const int v[RP]={19,20,21,22,16,17,4,12,20,7,13,22};
    S.goalH=S.goalQ=0.;
    for(int i=0;i<2;i++){
        int p=i?v[k]:u[k],w=p/8;
        XState a=prefix[p];
        for(int j=6;j<=7;j++){
            XStep h;
            if(!xStep(a,f[j],j%2?1.:f[33+w],f[12+j],h,true))return false;
        }
        S.coef[i]=(i?(k>=9?0.:-1.):1.)/launch[4*p];
        S.before[i]=a;S.n[i]=f[36+w];
    }
    FM m;m.lens(f,1,0,7);m.space(f[19]/FREF);
    S.A=m.a;S.C=m.c/FREF;
    m.lens(f,1,10,11);
    S.a=m.c/FREF;S.b=m.d+S.a*f[21];S.m=f[37];S.invf=1./FREF;
    return true;
}
extern "C" __global__ void rpTest(const double*s,const double*launch,const XState*prefix,double*out,int*bad){
    int k=threadIdx.x;if(k>=RP)return;
    O6Transfer S;O6Branch p[2];int rays=0;
    if(!rpStart(S,s,launch,prefix,k)||S.candidates(s[8],s[20],p,rays)!=1){atomicAdd(bad,1);return;}
    double*g=out+k*8;
    S.goalH=g[0]=p[0].h;S.goalQ=g[1]=p[0].q;
    g[2]=fabs(s[9]-p[0].cr);g[3]=p[0].check;
    int m=S.candidates(s[8],0.,p,rays);
    g[4]=1.e4;g[5]=g[6]=0.;g[7]=m;
    for(int i=0;i<2;i++)if((m&(1<<i))&&fabs(p[i].t-s[20])<g[4]){
        g[4]=fabs(p[i].t-s[20]);g[5]=fabs(p[i].h);g[6]=fabs(p[i].q);
    }
    if(!(g[2]<2.e-11&&g[3]<1.e-10&&g[4]<2.e-5&&g[5]<1.e-9&&g[6]<1.e-10))atomicAdd(bad,1);
}
__device__ __noinline__ double rpProbe(const double*s,double*f,const double*launch,double price,
        double*row,int&started){
    FM m;m.lens(f,1,0,11);
    f[23]=s[23]+FREF*m.a; // replace by the change in BFL
    FM h;h.lens(s,1,0,11);f[23]-=FREF*h.a;
    double p=shapeRF(s,f,6);
    if(!(p>=0.&&fabs(m.c+1.)<1.e-8))return 1.e90;
    double shift=0.,e=probeRF(f,launch,shift,started);
    if(!(e>=0.&&fabs(shift)<3.))return 1.e90;
    row[0]=e;row[1]=shift;row[2]=p;row[3]=m.c+1.;
    return e+price*p;
}
extern "C" __global__ void rpPool(const double*s,const double*g,const int*use,I n,
       const int*list,I count,const double*launch,const XState*prefix,const double*goal,
       double span,double price,double factor,I off,I len,double*cost,double*row,unsigned long long*meter){
    int loc=blockIdx.x*blockDim.x+threadIdx.x;
    if(loc>=len)return;
    int id=off+loc,pair=id/RP,slot=pair/n,u=pair%n,k=id%RP;
    if(slot>=count)return;
    cost[id]=1.e90;
    if(!use[u])return;
    int v=list[slot];double f[60];
    unsigned long long*ct=meter+8*k;
    atomicAdd(ct,1ULL);
    rpSub(s,f,g,u,v);
    O6Transfer S;
    if(!rpStart(S,f,launch,prefix,k))return;
    S.goalH=goal[8*k]*factor;S.goalQ=goal[8*k+1]*factor;
    int rays=0,im=0,roots=0,allowed=0,tests=0;
    double best=1.e90,*dst=row+RPW*id,lo=0.,c0=f[8],prev[2]={},last[2]={-1.e20,-1.e20};
    int mask=0;
    #pragma unroll 1
    for(int l=-16;l<=16;l++){
        double x=l/16.,hi=c0+span*x*fabs(x);
        O6Branch r[2];int m=S.candidates(hi,0.,r,rays);
        for(int j=0;j<2;++j)if(m&(1<<j)){
            if((mask&(1<<j))&&prev[j]*r[j].q<=0.){
                double c;O6Branch z;tests++;
                if(S.root(j,lo,hi,prev[j],r[j].q,c,z,rays)&&fabs(c-last[j])>1.e-9){
                    last[j]=c;++roots;
                    f[8]=c;f[9]=z.cr;f[20]=z.t;
                    double diag[4],v0=rpProbe(s,f,launch,price,diag,im);
                    if(v0<1.e80)++allowed;
                    if(v0<best){
                        best=v0;dst[0]=u;dst[1]=v;dst[2]=k;dst[3]=j;
                        dst[4]=c;dst[5]=z.cr;dst[6]=z.t;
                        dst[7]=z.h;dst[8]=z.q;dst[9]=z.check;
                        for(int h=0;h<4;h++)dst[10+h]=diag[h];
                    }
                }
            }
            prev[j]=r[j].q;
        }
        lo=hi;mask=m;
    }
    cost[id]=best;
    atomicAdd(ct+1,1ULL);atomicAdd(ct+2,(unsigned long long)rays);
    atomicAdd(ct+3,(unsigned long long)tests);atomicAdd(ct+4,(unsigned long long)roots);
    atomicAdd(ct+5,(unsigned long long)im);atomicAdd(ct+6,(unsigned long long)allowed);
    atomicAdd(ct+7,(unsigned long long)(best<1.e80));
}

// Rank each glass combination once. For the first few candidates enforce
// distinct E5 identities, then retain any best unseen ordered pair.
extern "C" __global__ void rpTop(const double*cost,I n,I count,I take,I diverse,int*top,int*found){
    __shared__ double val[8];__shared__ int pos[8],pick;
    int t=threadIdx.x;
    for(int i=0;i<take;i++){
        double v=1.e79;int q=-1;
        for(int id=t;id<RP*n*count;id+=256){
            double h=cost[id];
            if(h<v){
                bool ok=true;
                for(int j=0;j<i;j++){
                   int a=top[j]/RP,b=id/RP;
                   if(a==b||(i<diverse&&a/n==b/n)){ok=false;break;}
                }
                if(ok){v=h;q=id;}
            }
        }
        rfMin(v,q);
        if(!(t&31)){val[t/32]=v;pos[t/32]=q;}
        __syncthreads();
        if(t<32){
            v=t<8?val[t]:1.e81;q=t<8?pos[t]:-1;
            rfMin(v,q);
            if(!t){pick=q;top[i]=pick;if(pick>=0)*found=i+1;}
        }
        __syncthreads();
        if(pick<0)return;
    }
}
extern "C" __global__ void rpEmit(const double*s,const double*base,const double*g,const double*launch,
       const double*cost,const double*row,const int*top,I size,double price,double*Z,double*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=size)return;
    int id=top[i];const double*a=row+id*RPW;
    double*d=info+i*(RPW+6);
    for(int h=0;h<RPW;h++)d[h]=a[h];
    d[RPW]=cost[id];
    int u=int(a[0]),v=int(a[1]);double f[60],test[4]={};int nr=0;
    rpSub(s,f,g,u,v);
    d[RPW+1]=rpProbe(s,f,launch,price,test,nr);
    for(int h=0;h<4;h++)d[RPW+2+h]=test[h];
    for(int arm=0;arm<2;arm++){
        double*dest=Z+64*(i*2+arm);
        for(int h=0;h<64;h++)dest[h]=base[h];
        for(int h=0;h<6;h++)dest[33+h]=f[33+h];
        dest[45]=u;dest[46]=v;
        if(arm){
            dest[8]=100.*a[4]*(f[37]-1.);dest[9]=-100.*a[5]*(f[37]-1.);
            dest[20]=a[6]/f[37];
        }
        dest[23]+=(arm?a[11]:test[1])/.05;
        dest[48]=.0002;dest[49]=0.;dest[50]=i;dest[51]=arm;
    }
}
