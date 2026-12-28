// Differentiation in *output* ray angle at fixed detector point.
// Geometry in mm and curvature in inverse mm. All ray directions are
// optical momenta. No finite differences and no differentiation of an
// aiming loop in this branch (stop tangent to first-surface vertex).
#ifndef __CUDACC__
#include <cmath>
using namespace std;
#define RAY inline
#else
#define RAY __device__ __forceinline__
#endif
namespace shell {
struct Vector {double x,y,z;};
RAY Vector operator+(Vector a,Vector b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
RAY Vector operator-(Vector a,Vector b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
RAY Vector operator*(double a,Vector b){return {a*b.x,a*b.y,a*b.z};}
RAY double dot(Vector u,Vector v){return u.x*v.x+u.y*v.y+u.z*v.z;}
struct Face {
    Vector point,post;
    double K,path,gamma,exitcos;
};
struct Lens {
    double c[4],t[4],n[4],Y[3],P[3],f,A;
    RAY void init(const double*z,const double*g){
        n[0]=1.;n[1]=g[1];n[2]=1.;n[3]=g[4];f=100.+z[8];
        A=1.;double p=0.;
        #pragma unroll
        for(int k=0;k<3;k++){
            c[k]=.01*z[k];t[k]=10.*z[k+3];Y[k]=A;
            p-=c[k]*(n[k+1]-n[k])*A;
            P[k]=p;A+=p*t[k]/n[k+1];
        }
        c[3]=(p+1./f)/(A*(1.-n[3]));t[3]=A*f+.1*z[6];
    }
    RAY void pull(double*d){
        double dp=d[4]/(A*(1.-n[3])),da=d[8]*f-d[4]*c[3]/A;
        #pragma unroll
        for(int k=2;k>=0;k--){
            double jump=n[k+1]-n[k];
            d[5+k]+=P[k]*da/n[k+1];
            dp+=t[k]*da/n[k+1];
            d[k+1]-=jump*Y[k]*dp;
            da-=jump*c[k]*dp;
        }
        #pragma unroll
        for(int j=1;j<=3;j++)d[j]*=.01;
        #pragma unroll
        for(int j=4;j<=6;j++)d[j]=10.*d[j+1];
        d[7]=.1*d[8];
    }
    RAY bool trace(const double*g,int wave,const double*q,double si,double co,
                   double*dx,double*dy,bool derivatives=true,double*R1=nullptr,double*R2=nullptr){
        double ni[5]={1.,g[wave],1.,g[3+wave],1.};
        Face saved[4];
        Vector position={6.25*q[0],6.25*q[1],0.},u={0.,si,co};
        // path measures separation of successive actual points per unit
        // optical momentum in the homogeneous segment in between.
        #pragma unroll
        for(int k=0;k<4;k++){
            double r2=dot(position,position),h=u.z-c[k]*dot(position,u);
            double ni2=ni[k]*ni[k],delta=ni[k+1]*ni[k+1]-ni2;
            double ga2=h*h-c[k]*c[k]*ni2*r2;
            if(!(ga2>1.e-9&&ga2+delta>1.e-9&&h>0.))return false;
            double ga=sqrt(ga2),out=sqrt(ga2+delta);
            double l=c[k]*r2/(h+ga);
            Vector point=position+l*u,N={-c[k]*point.x,-c[k]*point.y,1.-c[k]*point.z};
            if(R1){
                double*rad=k<2?R1:R2;
                *rad=fmax(*rad,point.x*point.x+point.y*point.y);
            }
            double K=delta/(out+ga);
            u=u+K*N;
            if(!(u.z>.01))return false;
            double b=(t[k]-point.z)/u.z;
            if(k&&derivatives)saved[k-1].path+=l;
            saved[k]={point,u,K,b,ga,out};
            position=point+b*u;position.z=0.;
        }
        dx[0]=position.x;dy[0]=position.y;
        if(!derivatives)return true;
        // Two virtual rays anchored at X. Each is a directional derivative
        // with respect to one component of final transverse momentum.
        #pragma unroll
        for(int i=0;i<2;i++){
            double*res=i==0?dx:dy;
            Vector W=i==0?Vector{1.,0.,-u.x/u.z}:Vector{0.,1.,-u.y/u.z};
            Vector B={0.,0.,0.};
            #pragma unroll
            for(int k=3;k>=0;k--){
                Face e=saved[k];
                Vector Y=e.point;
                Vector N={-c[k]*Y.x,-c[k]*Y.y,1.-c[k]*Y.z};
                Vector pre=e.post-e.K*N;
                // Derivative of the generator for moving the entire suffix.
                res[k+5]=-W.z;
                Vector v=B-e.path*W;
                B=v-(dot(v,N)/e.exitcos)*e.post;
                Vector tmp=W+(e.K*c[k])*B;
                double dK=dot(tmp,pre)/e.gamma;
                W=tmp-dK*N;
                res[k+1]=.5*dot(Y,Y)*dK+e.K*dot(B,Y);
            }
            pull(res);
        }
        return true;
    }
};
}
#ifndef __CUDACC__
extern "C" int twist(const double*z,const double*g,const double*nodes,const double*angles,int n,double*data){
    shell::Lens lens;lens.init(z,g);
    for(int fi=0;fi<3;fi++)for(int k=0;k<3;k++)for(int j=0;j<n;j++){
        double*p=data+18*((fi*3+k)*n+j);
        if(!lens.trace(g,k,nodes+3*j,angles[2*fi],angles[2*fi+1],p,p+9))return 0;
    }
    return 1;
}
#endif

