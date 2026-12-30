// All quantities use f_d units, momentum n*theta and the front tangent reference.
// The two projections test the same meridional first-order colour and cubic
// constraints as d5_inverse.py. Only simple finite roots are sought for seeding.
#ifdef __CUDACC__
#define D5 __device__ __forceinline__
#else
#include <cmath>
#include <algorithm>
using std::sqrt;using std::abs;using std::min;using std::max;
#define D5 inline
#endif
struct D5Model{
    double n,m,q,x,y,Z,S,M,C;
    D5 void eq(double z,double *dst,double *v)const{
        double k0=Z+x/n,k1=S-x*x*x/(n*n*(n-1)*(n-1));
        double l0=x/n-y,l1=(y-x/(n*n))*((n*y-x)/(n-1))*((n*y-x)/(n-1));
        double p0=q*(1+y),p1=-((m+2)*(1+y)*z*z/m+(1+2*m)*(1-y*y)*z+m*m*(1+y*y*y))/((m-1)*(m-1));
        double beta=-x*x/(n*n*(n-1))+(y-x/(n*n))*(n*y-x)/(n-1)+((1+y)*(1+1/m)*z+m*(1-y*y))/(m-1);
        double t0=M,t1=C-beta;
        double f=-(m*m+z)*(m+z)/(q*m*(m-1)*(m-1));
        double h0=k0-l0-p0-x*t0,h1=k1-l1-p1-x*t1;
        double a=k0*l1-k1*l0,b=k0*(p1+z*t1)-k1*(p0+z*t0);
        dst[0]=a+b;dst[1]=z*a+y*b;
        dst[2]=h0*f-h1;dst[3]=(x-y)*(p0*f-p1);
        if(v){
            v[0]=k0;v[1]=k1;v[2]=l0;v[3]=l1;v[4]=p0;v[5]=p1;v[6]=t0;v[7]=t1;v[8]=f;
        }
    }
    D5 void polynomial(double *p)const{
        double t[4],s[4],a[4];
        eq(-1.,t,nullptr);eq(0.,a,nullptr);eq(1.,s,nullptr);
        double b[4],c[4];
        for(int i=0;i<4;i++){b[i]=.5*(s[i]-t[i]);c[i]=.5*(s[i]+t[i])-a[i];}
        p[0]=a[0]*a[3]-a[1]*a[2];
        p[1]=a[0]*b[3]+b[0]*a[3]-a[1]*b[2]-b[1]*a[2];
        p[2]=a[0]*c[3]+b[0]*b[3]+c[0]*a[3]-a[1]*c[2]-b[1]*b[2]-c[1]*a[2];
        p[3]=c[0]*b[3]+b[0]*c[3]-c[1]*b[2]-b[1]*c[2];
        p[4]=c[0]*c[3]-c[1]*c[2];
    }
    D5 bool recover(double z,double *out)const{
        double p[4],v[9];
        eq(z,p,v);
        double w=fabs(p[1])>fabs(p[3])?-p[0]/p[1]:-p[2]/p[3];
        double k=1+y*w,h=1+z*w,zk=z*k;
        // 4x2 linear system for r and the rear chromatic product. Use
        // the largest absolute minor, including at equal pupil shifts.
        double a[4]={x*v[0],x*v[1],v[0],v[1]};
        double b[4]={zk,zk*v[8],h,h*v[8]};
        double c[4]={v[0]-v[2]-k*v[4],v[1]-v[3]-k*v[5],v[6]-w*v[4],v[7]-w*v[5]};
        double R=0.,U=0.,det=0.;
        for(int j=0;j<4;j++)for(int i=0;i<j;i++){
            double d=a[i]*b[j]-b[i]*a[j];
            if(fabs(d)>fabs(det)){det=d;R=c[i]*b[j]-b[i]*c[j];U=a[i]*c[j]-c[i]*a[j];}
        }
        if(!(fabs(det)>1.e-20))return false;
        R/=det;U/=det;
        double err=0.;
        for(int j=0;j<4;j++)err+=fabs(a[j]*R+b[j]*U-c[j]);
        double H=1/(1-x*R),B=k*H,F=U*B/(q*(1+z/m));
        out[0]=z;out[1]=R*H;out[2]=w*H;out[3]=F;out[4]=H;out[5]=B;out[6]=B+z*F;out[7]=err;
        return err<1.e-6 && fabs(H)+fabs(B)+fabs(F)<1.e7;
    }
};

template<int N> D5 double d5val(const double *c,double x){
    double r=c[N];
    for(int j=N-1;j>=0;j--)r=r*x+c[j];
    return r;
}
template<int N> D5 int d5isolate(const double*p,const double*crit,int n,double limit,double *roots){
    int count=0;
    double a=-limit,fa=d5val<N>(p,a);
    for(int j=0;j<=n && count<N;j++){
        double b=j==n?limit:crit[j],fb=d5val<N>(p,b);
        if(fa*fb<0.){
            double lo=a,hi=b;
            for(int it=0;it<46;it++){
                double m=(lo+hi)*.5,r=d5val<N>(p,m);
                if(fa*r<=0.)hi=m;else lo=m;
            }
            double r=(lo+hi)*.5;
            double der=p[N]*N;
            for(int k=N-1;k>=1;k--)der=der*r+k*p[k];
            if(fabs(der)>1.e-18){
                double u=r-d5val<N>(p,r)/der;
                if(u>=lo && u<=hi)r=u;
            }
            roots[count++]=r;
        }else if(fb==0. && b<limit)roots[count++]=b;
        a=b;fa=fb;
    }
    return count;
}
D5 int d5roots(const double*p,double limit,double *z){
    double t[4]={p[1],2*p[2],3*p[3],4*p[4]};
    double a=6*p[4],b=3*p[3],c=p[2],D=b*b-4*a*c;
    double v[2],q[3];int k=0;
    if(D>0.){
        double g=-.5*(b+copysign(sqrt(D),b));
        if(a!=0. && fabs(g/a)<limit)v[k++]=g/a;
        if(g!=0. && fabs(c/g)<limit)v[k++]=c/g;
        if(k==2&&v[0]>v[1]){double r=v[0];v[0]=v[1];v[1]=r;}
    }
    int l=d5isolate<3>(t,v,k,limit,q);
    return d5isolate<4>(p,q,l,limit,z);
}

D5 int d5do(const double* f,double limit,double *out){
    D5Model m={f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7],f[8]};
    double r[4],p[5];m.polynomial(p);
    int n=d5roots(p,limit,r),a=0;
    for(int i=0;i<n;i++)if(m.recover(r[i],out+8*a))a++;
    return a;
}
#ifdef __CUDACC__
extern "C" __global__ void d5_test(const double *input,int N,double lim,double *out,int *count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<N)count[i]=d5do(input+i*9,lim,out+i*32);
}
#else
extern "C" void d5_test(const double *input,int N,double lim,double *out,int *count){
    for(int i=0;i<N;i++)count[i]=d5do(input+i*9,lim,out+i*32);
}
#endif
