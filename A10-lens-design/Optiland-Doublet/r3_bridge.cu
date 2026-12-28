// L and R: every traced object depends on a single glass. A derivative
// in the common paraxial parameters is reused in every joined pair.
using namespace join;
extern "C" __global__ void make_panels(const double*G,const int*index,int K,
            const double*par,const double*scale,const double*nodes,const double*sines,
            int n,int side,int mode,double eps,double*out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int R=9*n;
    if(j>=K*R)return;
    int id=index[j/R],lane=j%R;
    panel(G+3*id,par,scale,nodes+3*(lane%n),sines[lane/(3*n)],(lane/n)%3,side,mode,eps,R,
          out+(id*(side?80:32)*R)+lane);
}

JOIN double sum_lanes(double v){
    for(int n=16;n;n>>=1)v+=__shfl_xor_sync(0xffffffff,v,n);
    return v;
}
extern "C" __global__ void gram_pairs(const int*pairs,int B,const double*L,const double*H,
              const double*nodes,int n,double f,double*out){
    int lane=threadIdx.x%32,k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=B)return;
    int i=pairs[2*k],j=pairs[2*k+1],m=3*n,R=m*3;
    double hist[36]={};
    double w=lane<m?nodes[3*(lane%n)+2]/3.:0.;
    for(int field=0;field<3;field++){
        double x[8]={},y[8]={};
        if(lane<m){
            int index=field*m+lane;
            combine(L+32*R*i+index,H+80*R*j+index,R,f,x,y);
        }
        #pragma unroll
        for(int d=0;d<8;d++)y[d]-=sum_lanes(w*y[d]);
        #pragma unroll
        for(int d=0;d<8;d++){
            #pragma unroll
            for(int e=0;e<=d;e++)
                hist[d*(d+1)/2+e]+=(w/3.)*(x[d]*x[e]+y[d]*y[e]);
        }
    }
    #pragma unroll
    for(int d=0;d<36;d++){
        double v=sum_lanes(hist[d]);
        if(lane==(d%32))out[36*k+d]=v;
    }
}
extern "C" __global__ void rank_pairs(const double*G,const int*pairs,int B,const double*par,
           const double*scale,double*grams,double ridge,double cutoff,double quartic,double*out){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=B)return;
    double t[10];fit(grams+36*k,ridge,t);
    double *p=out+22*k;
    p[0]=1.e30;
    for(int i=0;i<10;i++)p[1+i]=t[i];
    if(!isfinite(t[0])||!isfinite(t[1])||!isfinite(t[2])||t[0]<-1.e-9)return;
    double cr[8];
    cr[7]=par[7];
    double ix[6];
    for(int i=0;i<6;i++)ix[i]=G[3*pairs[2*k+i/3]+i%3];
    double a=fmin(1.,cutoff/(1.e-24+sqrt(t[2])));
    for(int rep=0;rep<10;rep++){
        for(int i=0;i<7;i++)cr[i]=par[i]+scale[i]*t[3+i]*a;
        Frame c;c.init(cr);
        if(c.export_z(ix,p+12)){
            p[11]=a;
            double w=a*a*t[2];
            p[0]=t[1]+a*(2.-a)*(t[0]-t[1])+quartic*w*w;
            p[21]=w;
            return;
        }
        a*=.5;
    }
}

