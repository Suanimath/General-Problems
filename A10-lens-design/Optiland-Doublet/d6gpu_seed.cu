// Device-only quadrature and glass exchange.  ABCD uses the vector [y, n*u].
// Full circles for validation. Even half azimuths with symmetric endpoint
// weights for optimization. Chief and rim rays constrain footprints only.
extern "C" __global__ void samples6(int nr,int na,int rim,double edge,int full,int total,double *P){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    const double pi=3.1415926535897932384626433832795;
    double x=0.,y=0.,w=0.;
    int m=na+(full?0:1);
    if(i>0&&i<=m*nr){
        int j=(i-1)/m,k=(i-1)%m;
        double t=-cos(pi*(j+.75)/(nr+.5)),dt=0.;
        for(int it=0;it<14;it++){
            double p=1.,q=0.;
            for(int a=1;a<=nr;a++){double b=q;q=p;p=((2*a-1)*t*q-(a-1)*b)/a;}
            dt=nr*(t*p-q)/(t*t-1.);
            double del=p/dt;t-=del;
            if(fabs(del)<5.e-16)break;
        }
        w=1./((1.-t*t)*dt*dt*na);
        if(!full&&(k==0||k==na))w*=.5;
        double a=(full?2.:1.)*pi*k/na,r=sqrt(.5+.5*t);
        x=r*sin(a);y=r*cos(a);
    }else if(i>m*nr){
        int j=i-1-m*nr;
        double a=2.*pi*j/rim;
        x=edge*sin(a);y=edge*cos(a);
    }
    P[3*i]=x;P[3*i+1]=y;P[3*i+2]=w;
}
__device__ inline double sq6(double t){return t*t;}
__device__ inline double vd6(const double *p){return (p[1]-1.)/(p[0]-p[2]);}
extern "C" __global__ void unique6(const double *cat,int n,const int *blocked,int *keep,int *count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const double *g=cat+3*i;
    bool ok=!blocked[i]&&g[0]>g[1]&&g[1]>g[2]&&g[2]>1.;
    for(int j=0;j<i&&ok;j++)if(!blocked[j]){
        const double *v=cat+3*j;
        if(g[1]==v[1]&&g[0]==v[0]&&g[2]==v[2])ok=false;
    }
    keep[i]=ok;
    if(ok)atomicAdd(count,1);
}
struct Matrix6{
    double a,b,c,d;
    __device__ inline void glass(double p,double h,double q){
        c-=p*a;d-=p*b;
        a+=h*c;b+=h*d;
        c-=q*a;d-=q*b;
    }
    __device__ inline void space(double g){a+=g*c;b+=g*d;}
};
__device__ inline Matrix6 train6(const double *s,double n,double m){
    Matrix6 t={1.,0.,0.,1.};
    t.glass((n-1.)*s[0],s[4]/n,(1.-n)*s[1]);
    t.space(s[5]);
    t.glass((m-1.)*s[2],s[6]/m,(1.-m)*s[3]);
    return t;
}
// Preserve d-line powers and reduced glass thicknesses. The F/C rows
// are compared at the original sensor to expose anomalous dispersion.
__device__ inline double key6(const double *s,const double *g,const double *u,const double *v){
    if(!(vd6(u)<vd6(v)))return 1.e90;
    double t[8];
    double a=(g[1]-1.)/(u[1]-1.),b=(g[4]-1.)/(v[1]-1.);
    t[0]=a*s[0];t[1]=a*s[1];t[2]=b*s[2];t[3]=b*s[3];
    t[4]=s[4]*u[1]/g[1];t[5]=s[5];t[6]=s[6]*v[1]/g[4];t[7]=s[7];
    double err=0.;
    for(int k=0;k<=2;k+=2){
        Matrix6 r=train6(t,u[k],v[k]),o=train6(s,g[k],g[3+k]);
        r.space(s[7]);o.space(s[7]);
        err+=sq6(6.25*(r.a-o.a))+sq6(.0524*(r.b-o.b));
    }
    return err+2.e-6*(sq6(a-1.)+sq6(b-1.));
}
__device__ inline bool before6(double x,int i,double y,int j){
    return x<y||(x==y&&i<j);
}
__device__ inline void minimum6(double x,int id,double *d,int *p){
    int k=threadIdx.x; d[k]=x;p[k]=id;
    __syncthreads();
    for(int off=blockDim.x/2;off>0;off/=2){
        if(k<off&&before6(d[k+off],p[k+off],d[k],p[k])){d[k]=d[k+off];p[k]=p[k+off];}
        __syncthreads();
    }
}
extern "C" __global__ void pairs6(const double *s,const double *g,const double *cat,const int *keep,
                                int n,int start,int chunks,double *d,int *p){
    __shared__ double du[128];__shared__ int ix[128];
    int k=blockIdx.x+start,i=k*128+threadIdx.x,b=blockIdx.y;
    double x=1.e90;
    if(i<n*n){
        int l=i/n,r=i%n;
        if(keep[l]&&keep[r]) x=key6(s+16*b,g+6*b,cat+3*l,cat+3*r);
    }
    minimum6(x,i,du,ix);
    if(!threadIdx.x){d[b*chunks+k]=du[0];p[b*chunks+k]=ix[0];}
}
extern "C" __global__ void stripe6(const double *d,const int *p,int chunks,int stripes,int n,
                                 const int *anchor,int *ids,double *km){
    __shared__ double du[128];__shared__ int ix[128];
    int r=blockIdx.x,b=blockIdx.y,k=threadIdx.x,j=b*stripes+r;
    double x=1.e90;int h=0;
    for(int i=r+stripes*k;i<chunks;i+=128*stripes){
        int a=b*chunks+i;
        if(before6(d[a],p[a],x,h)){x=d[a];h=p[a];}
    }
    minimum6(x,h,du,ix);
    if(!k){
        bool old=r==0||du[0]>=1.e89;
        ids[2*j]=old?anchor[2*b]:ix[0]/n;
        ids[2*j+1]=old?anchor[2*b+1]:ix[0]%n;
        km[j]=old?0.:du[0];
    }
}
// Prescribe a first lens and gap, then derive a complete second element by
// M_2 = M_0 [ T(g) M_1 ]^{-1}. Each R(q)T(h)R(p) has
// h=B, p=(1-A)/B, q=(1-D)/B. This preserves the entire primary ABCD.
__device__ inline bool exchange6(const double *s,const double *g,const double *G,
                                 double dp,double dq,double ds,double dg,double *z,double &err){
    double n=G[1],m=G[4];
    Matrix6 T=train6(s,g[1],g[4]),L={1.,0.,0.,1.};
    double p=(g[1]-1.)*s[0]+dp,q=(1.-g[1])*s[1]+dq,b=s[4]/g[1]*ds,gap=s[5]*dg;
    L.glass(p,b,q);L.space(gap);
    double A=T.a*L.d-T.b*L.c,B=-T.a*L.b+T.b*L.a,D=-T.c*L.b+T.d*L.a;
    if(!(B*m>2.&&b*n>2.&&gap>0.))return false;
    double t[8]={p/(n-1.),q/(1.-n),(1.-A)/(B*(m-1.)),(1.-D)/(B*(1.-m)),b*n,gap,B*m,s[7]};
    Matrix6 U=train6(t,n,m);
    err=fmax(fmax(fabs(U.a-T.a),fabs(U.d-T.d)),fmax(.01*fabs(U.b-T.b),100.*fabs(U.c-T.c)));
    if(!(err<1.e-10))return false;
    for(int j=0;j<3;j++){z[j]=100.*t[j];z[3+j]=.1*t[4+j];}
    return true;
}
extern "C" __global__ void seeds6(const double *anchor,const double *state,const double *glass,const double *cat,
        const int *shortlist,int stripes,int arms,double *X,double *G,int *I,int *S,double *ab){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=2*arms*stripes)return;
    int a=k/stripes%arms,b=k/(stripes*arms),i=b*stripes+k%stripes;
    double *z=X+k*9,*v=G+k*6;
    const double *s=state+b*16,*g=glass+b*6;
    for(int j=0;j<2;j++){
        int id=shortlist[2*i+j];
        I[2*k+j]=id;
        for(int t=0;t<3;t++)v[3*j+t]=cat[3*id+t];
    }
    for(int j=0;j<9;j++)z[j]=anchor[9*b+j];
    S[k]=a==3?0:10;ab[k]=-1.;
    if(a>0){
        double dp=0.,dq=0.,ds=1.,dg=1.;
        if(a>=2){
            double sign=(k%2)?1.:-1.;
            dp=sign*.00016;dq=-sign*.00035;ds=1.+sign*.023;dg=a==2?1.6:.63;
        }
        double err=0.;
        if(exchange6(s,g,v,dp,dq,ds,dg,z,err))ab[k]=err;
        else ab[k]=-2.;
    }
    z[8]=.99999998;
}
// Best and best non-reference within each fixed-budget cohort. Also keep
// the original glass in every arm, so a mixed-glass winner cannot hide it.
extern "C" __global__ void pick6(int chunks,int L,int arms,const double *G,const double *anchors,const double *cost,
    const double *extra,const int *status,const double *ab,int *winners,double *counts){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=chunks)return;
    int r=k*L,base=6*(k/arms),any=r,newg=-1;
    double lo=1.e99,lo2=1.e99;
    double *out=counts+7*k;
    for(int j=0;j<7;j++)out[j]=0.;
    for(int i=r;i<r+L;i++){
        if(ab[i]==-2.)out[4]+=1.;
        out[5]=fmax(out[5],ab[i]);
        out[6]+=extra[i*32+28];
        if(status[i]<1||!(cost[i]<1.e12))continue;
        bool ok=extra[32*i+27]>=0.;
        bool different=false;
        for(int j=0;j<6;j++)different|=G[6*i+j]!=anchors[base+j];
        out[0]+=1.;out[1]+=ok;out[2]+=different;out[3]+=ok&&different;
        double z=ok?extra[32*i+26]:(cost[i]+1.e6);
        if(z<lo){lo=z;any=i;}
        if(different&&z<lo2){lo2=z;newg=i;}
    }
    winners[3*k]=r;winners[3*k+1]=any;winners[3*k+2]=newg<0?r:newg;
}
extern "C" __global__ void gather6(int B,const int *src,const double *X,const double *G,const int *I,const int *S,
        const double *extra,double *z,double *g,int *ids,int *slot,double *state){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B)return;
    int j=src[i];
    for(int p=0;p<9;p++)z[9*i+p]=X[9*j+p];
    for(int p=0;p<6;p++)g[6*i+p]=G[6*j+p];
    for(int p=0;p<2;p++)ids[2*i+p]=I[2*j+p];
    slot[i]=S[j];
    for(int p=0;p<16;p++)state[16*i+p]=extra[32*j+p];
}
