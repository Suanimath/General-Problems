// A real tangent (epsilon^2=0) through a reverse sweep of Snell refraction.
// One block handles one design-direction-field. A field has a common
// vertical centroid across the three wavelengths, and reflection in x.
#define INL __device__ __forceinline__
#ifndef R3_TAYLOR
struct D {
    double a,b;
    INL D(){}
    INL D(double u):a(u),b(0.){}
    INL D(double u,double v):a(u),b(v){}
};
INL D operator+(D x,D y){return D(x.a+y.a,x.b+y.b);}
INL D operator-(D x,D y){return D(x.a-y.a,x.b-y.b);}
INL D operator-(D x){return D(-x.a,-x.b);}
INL D operator*(D x,D y){return D(x.a*y.a,x.a*y.b+x.b*y.a);}
INL D inv(D x){double y=1./x.a;return D(y,-(x.b*y)*y);}
INL D root(D x){double z=sqrt(x.a);return D(z,x.b*(.5/z));}
INL D warp_sum(D z){
    #pragma unroll
    for(int d=16;d;d/=2){
        z.a+=__shfl_down_sync(0xffffffff,z.a,d);
        z.b+=__shfl_down_sync(0xffffffff,z.b,d);
    }
    return z;
}
#endif
struct State {D x,y,l,m,w,c,u,r,b,g,o,s,t,Y,Z,K,L,M,W,h;};
INL void step(D &x,D &y,D &l,D &m,D c,D d,D u,D v,State& r){
    D a=x*x+y*y,w=root(u-l*l-m*m),b=w-c*(x*l+y*m);
    D g=root(b*b-c*c*u*a),o=root(g*g+v-u);
    D s=inv(b+g),t=c*a*s,Y=x+t*l,Z=y+t*m;
    D K=(v-u)*inv(o+g),L=l-c*K*Y,M=m-c*K*Z;
    D W=inv(root(v-L*L-M*M)),h=(d-t*w)*W;
    r={x,y,l,m,w,c,u,a,b,g,o,s,t,Y,Z,K,L,M,W,h};
    x=Y+h*L;y=Z+h*M;l=L;m=M;
}
INL void pull(const State&r,D &dx,D &dy,D &dl,D &dm,D&dc,D&dd,D&dn,bool enter){
    D phi=r.c*r.K;
    dd=(dx*r.L+dy*r.M)*r.W;
    dl=dl+r.h*(dx+r.L*r.W*dd);
    dm=dm+r.h*(dy+r.M*r.W*dd);
    D dp=-dl*r.Y-dm*r.Z;
    dx=dx-phi*dl;dy=dy-phi*dm;
    D ds=dx*r.l+dy*r.m-r.w*dd;
    D db=-ds*r.t*r.s,o=inv(r.o);
    D dg=(-dp*phi*o+db)*inv(r.g);
    db=db+dg*r.b;
    D dr=ds*r.c*r.s-.5*dg*r.c*r.c*r.u;
    dc=dp*r.K+ds*r.r*r.s-dg*r.c*r.u*r.r-db*(r.l*r.x+r.m*r.y);
    D dw=db-dd*r.t,wi=inv(r.w);
    dn=dn+(enter?(-dd*r.h*r.W+dp*r.c*o):(dw*wi-dp*r.c*o-dg*r.c*r.c*r.r));
    dl=dl+r.t*dx-r.c*db*r.x-r.l*wi*dw;
    dm=dm+r.t*dy-r.c*db*r.y-r.m*wi*dw;
    dx=dx+2.*dr*r.x-r.c*db*r.l;
    dy=dy+2.*dr*r.y-r.c*db*r.m;
}
extern "C" __global__ void tangent(const D *a,const double *p,const double* ang,int N,D *out){
    int sample=blockIdx.x/3,field=blockIdx.x%3;
    int t=threadIdx.x,w=blockDim.x/3,k=t/w,j=t%w;
    int nw=blockDim.x/32,warp=t/32,lane=t%32;
    a+=sample*14;out+=blockIdx.x*15;
    D n=a[8+k],v=a[11+k],n2=n*n,v2=v*v;
    double weight=j<N?p[3*j+2]:0.;
    D x(j<N?p[j*3]:0.),y(j<N?p[j*3+1]:0.),l(0.),m(ang[field]);
    State r[4];
    step(x,y,l,m,a[0],a[4],1.,n2,r[0]);
    step(x,y,l,m,a[1],a[5],n2,1.,r[1]);
    step(x,y,l,m,a[2],a[6],1.,v2,r[2]);
    step(x,y,l,m,a[3],a[7],v2,1.,r[3]);
    __shared__ double smem[11*24*sizeof(D)/sizeof(double)];
    D* shared=(D*)smem;
    if(t==w)shared[0]=y;
    __syncthreads();
    y=y-shared[0];
    D z=warp_sum(weight*y);
    __syncthreads();
    if(lane==0)shared[warp]=z;
    __syncthreads();
    D cy(0.);
    for(int j=0;j<nw;j++) cy=cy+shared[j];
    y=y-cy;
    double c=weight*(1.e6/3.);
    D vals[11];
    vals[0]=c*(x*x+y*y);
    D dx=(2.*c)*x,dy=(2.*c)*y,dl(0.),dm(0.);
    D gn(0.),gv(0.);
    pull(r[3],dx,dy,dl,dm,vals[4],vals[8],gv,false);
    pull(r[2],dx,dy,dl,dm,vals[3],vals[7],gv,true);
    pull(r[1],dx,dy,dl,dm,vals[2],vals[6],gn,false);
    pull(r[0],dx,dy,dl,dm,vals[1],vals[5],gn,true);
    vals[9]=gn*n;vals[10]=gv*v;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<11;j++){
        D q=warp_sum(vals[j]);
        if(lane==0)shared[warp*11+j]=q;
    }
    __syncthreads();
    if(t<15){
        int key=t<9?t:9+(t-9)/3;
        D v(0.);
        for(int j=0;j<nw;j++)if(t<9||j/(w/32)==(t-9)%3)v=v+shared[j*11+key];
        out[t]=v;
    }
}
// Both proposal models use the same catalogue ordering and quadratic score.
// We only need the best B pairs. Save each tile minimum as well as the full
// table. The B tiles with the smallest minima contain the best B pairs.
extern "C" __global__ void predict(const int* pair,const double* diff,const double* a,
                                   int n,double* score,double* tile){
    constexpr int tileSize=1024;
    int t=threadIdx.x, start=blockIdx.x*tileSize;
    double best=1.e300;
    for(int i=start+t;i<start+tileSize&&i<n;i+=blockDim.x){
        double x[6];
        #pragma unroll
        for(int j=0;j<6;j++)x[j]=diff[6*pair[2*i+j/3]+j];
        double q=a[0],p=0.,d=0.;
        #pragma unroll
        for(int j=0;j<6;j++){
            double w=0.;
            #pragma unroll
            for(int k=0;k<6;k++)w+=a[7+j*6+k]*x[k];
            q+=x[j]*(2.*a[1+j]+w);
            double y=x[j]*((j%3)==0?.56:((j%3)==1?.7:.32));
            p+=y*y;
        }
        #pragma unroll
        for(int j=0;j<7;j++){
            double w=0.;
            #pragma unroll
            for(int k=0;k<6;k++)w+=a[43+j*6+k]*x[k];
            d+=w*w;
        }
        q+=.003*p*p+1.e-4*d*d;
        score[i]=q;best=fmin(best,q);
    }
    __shared__ double v[256];
    v[t]=best;
    __syncthreads();
    for(int j=128;j>0;j/=2){
        if(t<j)v[t]=fmin(v[t],v[t+j]);
        __syncthreads();
    }
    if(!t)tile[blockIdx.x]=v[0];
}
