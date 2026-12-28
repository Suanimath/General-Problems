// A finite d-line marginal ray. Targets: intercept, sine error, mixed
// action, and its directional spectral derivative. Coefficients are
// evaluated in a compactified path-length coordinate in (0,1).
#ifndef __CUDACC__
#include <cmath>
using namespace std;
#define MC inline
#else
#define MC __device__ __forceinline__
#endif
namespace meritpath {
struct Line{
    double a,b;
    MC double at(double x)const{return a+x*b;}
};
MC Line operator+(Line x,Line y){return {x.a+y.a,x.b+y.b};}
MC Line operator-(Line x,Line y){return {x.a-y.a,x.b-y.b};}
MC Line operator*(double a,Line x){return {a*x.a,a*x.b};}
MC bool clip(Line x,double&lo,double&hi){
    if(x.b>0.)lo=fmax(lo,-x.a/x.b);
    else if(x.b<0.)hi=fmin(hi,-x.a/x.b);
    else if(x.a<0.)return false;
    return lo<=hi;
}
struct Cub{
    double t[4];
    MC double at(double x)const{return ((t[3]*x+t[2])*x+t[1])*x+t[0];}
};
MC Cub operator+(Cub x,Cub y){
    return {{x.t[0]+y.t[0],x.t[1]+y.t[1],x.t[2]+y.t[2],x.t[3]+y.t[3]}};
}
MC Cub operator*(double a,Cub x){
    return {{a*x.t[0],a*x.t[1],a*x.t[2],a*x.t[3]}};
}
MC Cub operator*(Line x,Cub p){
    return {{x.a*p.t[0],x.a*p.t[1]+x.b*p.t[0],x.a*p.t[2]+x.b*p.t[1],x.a*p.t[3]+x.b*p.t[2]}};
}
MC void add(double*roots,int&n,double x){
    if(n<3 && (n==0||fabs(x-roots[n-1])>2.e-12))roots[n++]=x;
}
MC int roots(Cub s,double lo,double hi,double*ans){
    double scale=0.;
    for(int k=0;k<4;k++)scale+=fabs(s.t[k]);
    if(!(scale>1.e-27)||!isfinite(scale))return 0;
    double a=3.*s.t[3],b=2.*s.t[2],c=s.t[1];
    double disc=b*b-4.*a*c;
    int n=1;double points[4]={lo,hi,0.,0.};
    if(disc>=0.){
        double q=-.5*(b+copysign(sqrt(disc),b));
        double u=(a!=0.?q/a:lo),v=(q!=0.?c/q:lo);
        double x=fmin(u,v),y=fmax(u,v);
        if(x>lo&&x<hi)points[n++]=x;
        if(y>lo&&y<hi&&y!=x)points[n++]=y;
    }
    points[n++]=hi;
    int h=0;
    for(int j=1;j<n;j++){
        double l=points[j-1],r=points[j],v=s.at(l),w=s.at(r);
        if(fabs(v)<=scale*4.e-15)add(ans,h,l);
        if(v*w<0.){
            for(int k=0;k<53;k++){
                double y=.5*(l+r),f=s.at(y);
                if(f==0.){l=r=y;break;}
                if((v<0.)==(f<0.)){l=y;v=f;}else r=y;
            }
            add(ans,h,.5*(l+r));
        }
        if(j==n-1&&fabs(w)<=scale*4.e-15)add(ans,h,r);
    }
    return h;
}

struct Family {
    double n[5],p[4],w[4],k[4],sag[4],sh[4],rho,f,e,D1,D2;
    Line Y[4],T[4],L[4];
    MC bool init(const double*g,const double*z){
        // z[0:2] aperture radius and f. z[2:5] true internal momenta
        // divided by rho/f. z[5:9] targets in millimetres.
        rho=z[0];f=z[1];e=z[5];D1=g[0]-g[2];D2=g[3]-g[5];
        n[0]=n[2]=n[4]=1.;n[1]=g[1];n[3]=g[4];
        for(int j=0;j<4;j++){
            p[j]=j<3?z[j+2]*rho/f:(z[6]-rho)/f;
            double u=j?p[j-1]:0.,v=j?w[j-1]:1.;
            double h=n[j+1]*n[j+1]-p[j]*p[j];
            if(!(h>1.e-12))return false;
            w[j]=sqrt(h);
            double dp=p[j]-u,dw=w[j]-v;
            double K=copysign(sqrt(dp*dp+dw*dw),n[j+1]-n[j]);
            double Nz=dw/K;
            k[j]=-dp/K;
            if(!(Nz>1.e-7 && Nz*v-k[j]*u>1.e-7 && Nz*w[j]-k[j]*p[j]>1.e-7))return false;
            sag[j]=k[j]/(1.+Nz);
            sh[j]=p[j]*p[j]/(n[j+1]+w[j]);
        }
        return rho>0.&&p[3]<-1.e-8;
    }
    MC void form(int col,double&opd,double&chrom){
        // homogeneous linear columns in (1,L1/f,L2/f,L3/f)
        double x=col==0?rho:0.,a=col==0?e:0.;
        double y[4],h[4],ell[4];
        for(int j=0;j<4;j++){
            y[j]=x;h[j]=sag[j]*x;
            ell[j]=j==3?(a-x)/p[3]:(col==j+1?f:0.);
            x+=p[j]*ell[j];
        }
        opd=-p[3]*a;
        for(int j=0;j<4;j++)opd+=(n[j]-n[j+1])*h[j]+n[j+1]*sh[j]*ell[j];
        chrom=D1*(sh[0]*ell[0]-h[0]+h[1])+D2*(sh[2]*ell[2]-h[2]+h[3]);
    }
    MC int solve(const double*z,double*ans,double*dbg,int mode){
        double A[4],B[4];
        for(int j=0;j<4;j++)form(j,A[j],B[j]);
        A[0]-=z[7];B[0]-=z[8];
        int i=1,j=2,l=3;
        double det=0.;
        for(int u=1;u<=3;u++)for(int v=u+1;v<=3;v++){
            double h=A[u]*B[v]-B[u]*A[v];
            if(fabs(h)>fabs(det)){i=u;j=v;l=6-i-j;det=h;}
        }
        if(!(fabs(det)>1.e-24))return -2;
        Line one={1.,-1.},h={0.,1.},a=A[0]*one+A[l]*h,b=B[0]*one+B[l]*h;
        L[l-1]=f*h;
        L[i-1]=(f/det)*(A[j]*b-B[j]*a);
        L[j-1]=(f/det)*(B[i]*a-A[i]*b);
        Y[0]=rho*one;
        for(int q=0;q<3;q++)Y[q+1]=Y[q]+p[q]*L[q];
        L[3]=(1./p[3])*(e*one-Y[3]);
        double lo=0.,hi=1.;
        for(int q=0;q<4;q++){
            T[q]=w[q]*L[q]+sag[q]*Y[q];
            if(q<3)T[q]=T[q]-sag[q+1]*Y[q+1];
            if(!clip(L[q],lo,hi))return -3;
            if(mode){
                double limit=q==3?59.999:(q==1?0.:1.9999);
                if(!clip(T[q]-limit*one,lo,hi))return -4;
            }
        }
        double v1=-(n[1]-1.)*k[0]/rho;
        Line a1=one+(v1/n[1])*T[0];
        Cub v={{v1,0.,0.,0.}},u={{a1.a,a1.b,0.,0.}},den={{1.,0.,0.,0.}};
        for(int q=1;q<4;q++){
            den=Y[q]*den;
            v=Y[q]*v+((n[q]-n[q+1])*k[q])*u;
            if(q<3)u=Y[q]*u+(1./n[q+1])*(T[q]*v);
        }
        Cub poly=v+(1./f)*den;
        if(dbg){
            for(int q=0;q<4;q++)dbg[q]=poly.t[q];
            dbg[4]=lo;dbg[5]=hi;dbg[6]=l;dbg[7]=det;
        }
        return roots(poly,lo,hi,ans);
    }
    MC bool recover(double a,double*out,int mode){
        double H=1.-a;
        if(!(H>1.e-11))return false;
        double t[4],c[4],A=1.,v=0.,p1=0.,phi=0.;
        for(int j=0;j<4;j++){
            double y=Y[j].at(a);t[j]=T[j].at(a)/H;
            if(!(fabs(y)>H*1.e-8 && L[j].at(a)>0.))return false;
            c[j]=k[j]*H/y;
            v-=(n[j+1]-n[j])*A*c[j];
            if(j<3)A+=v*t[j]/n[j+1];
            if(j==1)p1=-v;
        }
        if(!(fabs(1.+v*f)<3.e-7&&fabs(A)>1.e-7))return false;
        phi=(n[3]-1.)*(c[2]-c[3]+(n[3]-1.)*t[2]*c[2]*c[3]/n[3]);
        if(mode){
            if(!(c[0]>0.&&A>.10&&t[3]>59.998&&t[1]>=-1.e-7&&t[0]>1.999&&t[2]>1.999))return false;
            bool rev=(n[1]-1.)*D2>(n[3]-1.)*D1;
            if(!((rev?p1>0.:p1<0.)&&(rev?phi<0.:phi>0.)))return false;
        }
        for(int j=0;j<3;j++){out[j]=100.*c[j];out[j+3]=.1*t[j];}
        out[6]=10.*(t[3]-f*A);out[7]=.5;out[8]=f-100.;
        out[9]=a;out[10]=c[3];out[11]=t[3];out[12]=v;
        return true;
    }
};
MC int propose(const double*g,const double*z,double*out,double*dbg,int mode){
    Family F;if(!F.init(g,z))return -1;
    double r[3];
    int n=F.solve(z,r,dbg,mode);
    if(n<=0)return n;
    int h=0;
    for(int j=0;j<n;j++)if(F.recover(r[j],out+13*h,mode))h++;
    return h?h:-5;
}
}
#ifndef __CUDACC__
extern "C" void generate(const double*g,const double*par,int N,double*r,double*dbg,int*cnt,int mode){
    for(int k=0;k<N;k++)cnt[k]=meritpath::propose(g+6*k,par+9*k,r+39*k,dbg+8*k,mode);
}
#endif

