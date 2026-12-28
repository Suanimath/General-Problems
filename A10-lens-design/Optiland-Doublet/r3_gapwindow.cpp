// Project all admissible positive real segment lengths to the first
// segment; at fixed first segment eliminate the third with the EFL equation.
// Every remaining optical band and length condition is then quadratic at most.
#include "r3_meritpath.cpp"
namespace gaps {
using namespace meritpath;
struct V {
    double a,b,c,d;
    MC V operator+(V y)const{return {a+y.a,b+y.b,c+y.c,d+y.d};}
    MC V operator-(V y)const{return {a-y.a,b-y.b,c-y.c,d-y.d};}
    MC double eval(double x,double y,double z)const{return a+b*x+c*y+d*z;}
};
MC V operator*(double t,V x){return {t*x.a,t*x.b,t*x.c,t*x.d};}
struct Q {
    double a,b,c;
    MC double at(double t)const{return a+t*(b+t*c);}
};
MC Q product(Line p,Line q){return {p.a*q.a,p.a*q.b+p.b*q.a,p.b*q.b};}
MC Q operator+(Q x,Q y){return {x.a+y.a,x.b+y.b,x.c+y.c};}
MC Q operator*(double t,Q x){return {t*x.a,t*x.b,t*x.c};}
MC bool cross2(V L,V R,double&lo,double&hi){
    return clip({(-R.c)*L.a+L.c*R.a,(-R.c)*L.b+L.c*R.b},lo,hi);
}
MC int split(Q q,double*points,int n,double lo,double hi){
    double a=q.c,b=q.b,c=q.a,disc=b*b-4.*a*c;
    if(disc<0.)return n;
    double t=-.5*(b+copysign(sqrt(disc),b));
    if(a!=0.){
        double v=t/a;
        if(v>lo&&v<hi)points[n++]=v;
    }
    if(t!=0.){
        double v=c/t;
        if(v>lo&&v<hi)points[n++]=v;
    }
    return n;
}
struct Window {
    Family F;
    V T[4],Y[4],L[4],W,C;
    V band[12];
    int n;
    bool rev;
    MC void build(const double*g,const double*z){
        V one={1.,0.,0.,0.};
        L[0]={0.,1.,0.,0.};L[1]={0.,0.,1.,0.};L[2]={0.,0.,0.,1.};
        Y[0]=F.rho*one;
        for(int j=0;j<3;j++)Y[j+1]=Y[j]+F.p[j]*L[j];
        L[3]=(1./F.p[3])*(F.e*one-Y[3]);
        for(int j=0;j<4;j++){
            T[j]=F.w[j]*L[j]+F.sag[j]*Y[j];
            if(j<3)T[j]=T[j]-F.sag[j+1]*Y[j+1];
        }
        double h[4],u[4];
        for(int j=0;j<4;j++)F.form(j,h[j],u[j]);
        W={h[0],h[1]/F.f,h[2]/F.f,h[3]/F.f};
        C={u[0],u[1]/F.f,u[2]/F.f,u[3]/F.f};
        n=0;
        for(int j=0;j<4;j++)band[n++]=L[j];
        for(int j=0;j<4;j++){
            double minval=j==3?60.:(j==1?0.:2.);
            band[n++]=T[j]-minval*one;
        }
        band[n++]=W+(z[9]-z[7])*one;band[n++]=(z[9]+z[7])*one-W;
        band[n++]=C+(z[10]-z[8])*one;band[n++]=(z[10]+z[8])*one-C;
        rev=(g[1]-1.)*F.D2>(g[4]-1.)*F.D1;
    }
    MC bool insert(V x,V*left,int&l,V*right,int&r,double&lo,double&hi){
        if(x.c>0.){
            for(int j=0;j<r;j++)if(!cross2(x,right[j],lo,hi))return false;
            left[l++]=x;
        }else if(x.c<0.){
            for(int j=0;j<l;j++)if(!cross2(left[j],x,lo,hi))return false;
            right[r++]=x;
        }else if(!clip({x.a,x.b},lo,hi))return false;
        return true;
    }
    MC bool project(double&lo,double&hi,int branch){
        // Fourier-Motzkin elimination. Positivity of the first power
        // in its assigned role is linear on a chosen sign of Y_2.
        double sg=branch?-1.:1.;
        double p1=(1.-F.n[1])*F.k[0]/F.rho;
        Line y={Y[1].a,Y[1].b};
        Line a={1.+p1*T[0].a/F.n[1],p1*T[0].b/F.n[1]};
        Line v=p1*y+((F.n[1]-1.)*F.k[1])*a;
        if(!clip(sg*y,lo,hi)||!clip((sg*(rev?-1.:1.))*v,lo,hi))return false;
        V left[40],right[40];int l=0,r=0;
        for(int i=0;i<n;i++){
            V s=band[i];
            if(!s.d){
                if(!insert(s,left,l,right,r,lo,hi))return false;
            }else if(s.d>0.){
                for(int j=0;j<n;j++){
                    V b=band[j];
                    if(b.d>=0.)continue;
                    V f=(-b.d)*s+s.d*b;
                    if(!insert(f,left,l,right,r,lo,hi))return false;
                }
            }
        }
        return lo<hi;
    }
    MC int solve(const double*g,const double*z,double*out,int branch){
        if(!F.init(g,z)||!(F.k[0]>0.))return -1;
        build(g,z);
        double lo=0.,hi=1.e18;
        if(!project(lo,hi,branch))return -2;
        double t=lo/(lo+F.f)+(hi/(hi+F.f)-lo/(lo+F.f))*z[11];
        if(!(t>0.&&t<1.))return -2;
        double x=F.f*t/(1.-t);
        double n1=F.n[1],m=F.n[3],y2=Y[1].a+Y[1].b*x;
        double v1=(1.-n1)*F.k[0]/F.rho;
        double a2=1.+v1*(T[0].a+T[0].b*x)/n1;
        if(fabs(y2)<1.e-10)return -3;
        double v2=v1+(n1-1.)*F.k[1]*a2/y2;
        Line den={1.,-1.},ell={0.,F.f};
        Line y=y2*den+F.p[1]*ell;
        Line gap=(T[1].a+x*T[1].b)*den+T[1].c*ell;
        Line a=a2*den+v2*gap;
        Line v=v2*y-((m-1.)*F.k[2])*a;
        Line u=v+(1./F.f)*y;
        double B=(1.-m)*F.k[3],K=F.w[2]-F.sag[3]*F.p[2];
        Line H=F.p[2]*u-(B*K/m)*v;
        Line J=B*(a+((F.sag[2]-F.sag[3])/m)*v)-u;
        double l=0.,h=1.;
        for(int j=0;j<n;j++){
            V f=band[j];
            if(!f.d&&!clip((f.a+f.b*x)*den+f.c*ell,l,h))return -4;
        }
        Q G=product(den,H),YJ=product(y,J);
        double points[32];int count=2;points[0]=l;points[1]=h;
        count=split({H.a,H.b,0.},points,count,l,h);
        count=split({y.a,y.b,0.},points,count,l,h);
        Q polys[12];
        for(int j=0;j<n;j++){
            V f=band[j];
            polys[j]=product((f.a+f.b*x)*den+f.c*ell,H)+f.d*YJ;
            if(f.d)count=split(polys[j],points,count,l,h);
        }
        for(int j=1;j<count;j++){
            double v0=points[j];int k=j;
            while(k&&points[k-1]>v0){points[k]=points[k-1];k--;}
            points[k]=v0;
        }
        int ok=0;
        for(int j=1;j<count;j++){
            double left=points[j-1],right=points[j];
            if(!(right>left+1.e-13))continue;
            double q=left+(right-left)*z[12];
            double div=G.at(q);
            if(!div||!isfinite(div))continue;
            bool good=true;
            for(int r=0;r<n;r++)if(polys[r].at(q)*div<0.){good=false;break;}
            if(!good)continue;
            double w=F.f*q/(1.-q),v3=YJ.at(q)/div;
            for(int i=0;i<4;i++){
                F.L[i]={L[i].eval(x,w,v3),0.};F.T[i]={T[i].eval(x,w,v3),0.};
                F.Y[i]={Y[i].eval(x,w,v3),0.};
            }
            double r[18];
            if(!F.recover(0.,r,1))continue;
            r[9]=x;r[13]=w;r[14]=v3;r[15]=W.eval(x,w,v3);r[16]=C.eval(x,w,v3);
            r[17]=right-left;
            if(!(fabs(r[15]-z[7])<=z[9]+1.e-11&&fabs(r[16]-z[8])<=z[10]+1.e-11))continue;
            // A pilot retains the widest admissible interval, not every
            // connected component of the transformed gap coordinate.
            if(!ok||out[17]<r[17])for(int k=0;k<18;k++)out[k]=r[k];
            ok++;
        }
        return ok;
    }
};
}
#ifndef __CUDACC__
extern "C" void admissible(const double*g,const double*z,int N,double*out,int*count,int branch){
    for(int i=0;i<N;i++){
        gaps::Window w;
        count[i]=w.solve(g+6*i,z+13*i,out+18*i,branch);
    }
}
#endif

