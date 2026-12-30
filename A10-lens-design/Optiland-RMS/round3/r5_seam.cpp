// Real rays in air, written as intercept and slope on the stop vertex
// plane. This is a coordinate plane, not an extra physical surface.
// Analytic differentials of the rear image with respect to all four
// ray coordinates. Reduced from a homogeneous ray to four coordinates
// only after refraction and propagation to the stop vertex plane.
#include <array>
#include <cmath>
#include <algorithm>
#include <vector>
namespace seam {
template<int N> struct D {
    double a,d[N?N:1]={};
    D(double v=0.):a(v){}
    static D variable(double x,int k){D y(x);if(k<N)y.d[k]=1.;return y;}
    D operator+(const D& b)const{
        D z(a+b.a);for(int k=0;k<N;k++)z.d[k]=d[k]+b.d[k];return z;
    }
    D operator-(const D& b)const{
        D z(a-b.a);for(int k=0;k<N;k++)z.d[k]=d[k]-b.d[k];return z;
    }
    D operator*(const D& b)const{
        D z(a*b.a);for(int k=0;k<N;k++)z.d[k]=a*b.d[k]+d[k]*b.a;return z;
    }
    D operator/(const D& b)const{
        D z(a/b.a);for(int k=0;k<N;k++)z.d[k]=(d[k]-z.a*b.d[k])/b.a;return z;
    }
    D root()const{
        D z(std::sqrt(a));for(int k=0;k<N;k++)z.d[k]=d[k]*(.5/z.a);return z;
    }
};
struct Lens{
    double c[12],d[12],n[3][13],a,b,A,B,C,D0,stop,scale;
    bool init(const double*z,const double*g,const double*params){
        A=D0=1.;B=C=0.;
        for(int k=0;k<3;k++){
            n[k][0]=1.;
            for(int j=0;j<12;j++)n[k][j+1]=j%2?1.:g[3*(j/2)+k];
        }
        for(int j=0;j<12;j++){
            if(j==5){a=A;b=B;}
            c[j]=z[j]*.01;d[j]=j<11?z[j+12]:0.;
            double p=c[j]*(n[1][j+1]-n[1][j]);
            C-=p*A;D0-=p*B;
            A+=C*d[j]/n[1][j+1];B+=D0*d[j]/n[1][j+1];
        }
        scale=-params[0]*C;
        if(!(a>.15&&scale>.2&&scale<4.))return false;
        stop=a*params[0]/(2.*params[1]);b*=scale;
        d[11]=-A/C+z[24]*.05;
        for(int j=0;j<12;j++){c[j]/=scale;d[j]*=scale;}
        return true;
    }
    template<int N,int mode>
    bool shoot(int k,const double*q,double*out,double*J)const{
        using V=D<N>;
        V x=V::variable(q[0],0),y=V::variable(q[1],1),l=V::variable(q[2],2),m=V::variable(q[3],3);
        V w=V(1.)/(V(1.)+l*l+m*m).root(),u=l*w,v=m*w;
        if(mode==2){x=x+l*d[5];y=y+m*d[5];}
        int first=mode==2?6:0,last=mode==2?12:6;
        for(int j=first;j<last;j++){
            V C(c[j]),h=x*x+y*y,B=w-C*(x*u+y*v),disc=B*B-C*C*h;
            if(!(B.a>0.&&disc.a>1.e-12))return false;
            V b=disc.root(),L=C*h/(B+b),z=w*L;
            x=x+u*L;y=y+v*L;
            if(mode==0&&j==5)break;
            V k0(n[k][j]/n[k][j+1]),T=V(1.)-k0*k0*(V(1.)-disc);
            if(!(T.a>1.e-12))return false;
            V p=T.root()-k0*b;
            u=k0*u-p*C*x;v=k0*v-p*C*y;w=k0*w+p*(V(1.)-C*z);
            if(!(w.a>1.e-6))return false;
            V travel=(V(j==5?0.:d[j])-z)/w;
            x=x+travel*u;y=y+travel*v;
        }
        out[0]=x.a;out[1]=y.a;
        if(mode==1){out[2]=u.a/w.a;out[3]=v.a/w.a;}
        for(int j=0;j<N;j++){J[j]=x.d[j];J[N+j]=y.d[j];}
        return std::isfinite(x.a+y.a);
    }
    bool front(int k,double tx,double ty,double slope,double*out)const{
        double z[]={tx/a,(ty-b*slope)/a,0.,slope};
        double p[2],J[4];
        for(int it=0;it<12;it++){
            if(!shoot<2,0>(k,z,p,J))return false;
            double dx=p[0]-tx,dy=p[1]-ty;
            if(std::max(std::abs(dx),std::abs(dy))<7.e-13)return shoot<0,1>(k,z,out,nullptr);
            double det=J[0]*J[3]-J[1]*J[2];
            if(!(std::abs(det)>1.e-10))return false;
            z[0]-=(dx*J[3]-dy*J[1])/det;
            z[1]-=(dy*J[0]-dx*J[2])/det;
        }
        return false;
    }
};

// mode 0: front ray line, 1: rear evaluation, 2: rear and Jacobian.
// All members of a library share a nominal entrance/stop scale.
extern "C" void r5cut(int mode,int B,int N,const double*params,const double*z,const double*G,
                      const double*nodes,const double*line,int stride,double*out,double*J,int*valid) {
    static constexpr double deg[5]={0.,7.,10.,12.,14.};
    for(int j=0;j<B;j++){
        Lens L;
        bool ok=L.init(z+25*j,G+18*j,params);
        for(int f=0;f<5&&ok;f++){
            double slope=std::tan(deg[f]*3.14159265358979323846/180.);
            for(int k=0;k<3&&ok;k++)for(int i=0;i<N;i++){
                int ii=(3*f+k)*N+i,p=15*N*j+ii;
                if(mode==0)ok=L.front(k,nodes[3*i]*L.stop,nodes[3*i+1]*L.stop,slope,out+4*p);
                else{
                    auto q=line+4*(stride*j+ii);
                    ok=mode==1?L.shoot<0,2>(k,q,out+2*p,nullptr):L.shoot<4,2>(k,q,out+2*p,J+8*p);
                }
                if(!ok)break;
            }
        }
        valid[j]=int(ok);
    }
}
}
