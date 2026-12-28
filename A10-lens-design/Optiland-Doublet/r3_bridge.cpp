// Two independent element panels. The only joint operation is a
// symplectic contraction in the air gap, followed by a 7x7 solve.
#ifndef __CUDACC__
#include <cmath>
using namespace std;
#define JOIN inline
#else
#define JOIN __device__ __forceinline__
#endif

namespace join {
struct Slope {
    double a,x,y;
    JOIN Slope(double v=0.,double b=0.,double c=0.):a(v),x(b),y(c){}
};
JOIN Slope operator-(Slope u){return {-u.a,-u.x,-u.y};}
JOIN Slope operator+(Slope u,Slope v){return {u.a+v.a,u.x+v.x,u.y+v.y};}
JOIN Slope operator-(Slope u,Slope v){return u+(-v);}
JOIN Slope operator*(Slope u,Slope v){
    return {u.a*v.a,u.x*v.a+u.a*v.x,u.y*v.a+u.a*v.y};
}
JOIN Slope operator/(Slope u,Slope v){
    double q=1./v.a,t=u.a*q;
    return {t,q*(u.x-t*v.x),q*(u.y-t*v.y)};
}
JOIN Slope positive(Slope v){
    double a=sqrt(v.a),b=.5/a;
    return {a,b*v.x,b*v.y};
}
JOIN double positive(double v){return sqrt(v);}

template<typename T> struct Line {
    T X,Y,l,p,w;
    JOIN void advance(double c,double d,double eta){
        T b=w-c*(X*l+Y*p),rho=X*X+Y*Y;
        T gamma=positive(b*b-c*c*rho);
        T tau=c*rho/(b+gamma);
        T H=w*tau;
        X=X+tau*l;Y=Y+tau*p;
        T K=positive(1.-eta*eta*(1.-gamma*gamma))-eta*gamma;
        l=eta*l-K*c*X;p=eta*p-K*c*Y;w=eta*w+K*(1.-c*H);
        T delta=(d-H)/w;X=X+delta*l;Y=Y+delta*p;
    }
};

struct Frame {
    double b,r,T,g,v,u,dz,f;
    JOIN void init(const double*p){
        b=p[0];r=p[1];T=p[2];g=p[3];v=p[4];u=p[5];dz=p[6];f=p[7];
    }
    JOIN void front(double n,double&c1,double&c2,double&t){
        double a=b-g*r,e=b*T-g*(1./b+r*T),x=(a-1.)/e;
        c1=-x/(n-1.);c2=(r-x)/(a*(n-1.));t=n*e;
    }
    JOIN void rear(double m,double&c3,double&c4,double&B,double&D){
        double A=b+u*v/m;
        c3=(r-v)/((m-1.)*b);c4=-(v+1.)/((m-1.)*A);
        B=A+dz;D=(1.-u/(m*b))/A-T;
    }
    JOIN void forward(double n,double N,double x,double y,double s,double*out){
        double a,c,t;front(n,a,c,t);
        Line<double> l={x,y,0.,s,sqrt(1.-s*s)};
        l.advance(a,t,1./N);l.advance(c,g,N);
        out[0]=l.X;out[1]=l.Y;out[2]=l.l;out[3]=l.p;
    }
    JOIN void backward(double m,double M,double x,double y,double s,int mode,double*out){
        double a,c,B,D;rear(m,a,c,B,D);
        Slope X(-x,1.,0.),Y(-y+D*s,0.,1.),W=positive(1.-X*X-Y*Y);
        Line<Slope> q={-B*X/W,s-B*Y/W,-X,-Y,W};
        q.advance(-c,u,1./M);q.advance(-a,0.,M);
        Slope l=-q.l,p=-q.p;
        // Image height estimate = A * (x_front,p_front,1). The gradient
        // rows of A are the signed transpose of the reverse differential.
        out[0]=l.x;out[1]=p.x;out[2]=-q.X.x;out[3]=-q.Y.x;
        out[5]=l.y;out[6]=p.y;out[7]=-q.X.y;out[8]=-q.Y.y;
        if(mode==0){
            out[0]=-r;out[1]=0.;out[2]=b;out[3]=0.;
            out[5]=0.;out[6]=-r;out[7]=0.;out[8]=b;
        }
        for(int j=0;j<10;j+=5)
            out[j+4]=-out[j]*q.X.a-out[j+1]*q.Y.a-out[j+2]*l.a-out[j+3]*p.a;
    }
    JOIN bool export_z(const double*G,double*z){
        double a,c,t,d,e,B,D;
        front(G[1],a,c,t);rear(G[4],d,e,B,D);
        z[0]=100.*a/f;z[1]=100.*c/f;z[2]=100.*d/f;
        z[3]=.1*t*f;z[4]=.1*g*f;z[5]=.1*u*f;
        z[6]=10.*dz*f;z[7]=.5;z[8]=f-100.;
        double q=G[4]-1.,phi=q*(d-e+q/G[4]*u*d*e);
        double ab=(G[1]-1.)*(G[3]-G[5])-q*(G[0]-G[2]);
        return a>0.&&g>=0.&&t*f>=1.9&&u*f>=1.9&&B*f>52.&&ab*r<0.&&ab*phi<0.
               &&fabs(c)<15.&&fabs(d)<15.&&fabs(e)<15.&&fabs(dz)<.15;
    }
};
JOIN void single(const double*index,const double*par,const double*node,double s,int k,int side,int mode,double*out){
    Frame p;p.init(par);double x=node[0]*6.25/p.f,y=node[1]*6.25/p.f;
    if(side==0)p.forward(index[1],index[k],x,y,s,out);
    else p.backward(index[1],index[k],x,y,s,mode,out);
}
JOIN void panel(const double*index,const double*par,const double*scale,const double*node,double s,
               int k,int side,int mode,double eps,int stride,double*out){
    int n=side?10:4;
    double v[10],w[10],p[8];
    single(index,par,node,s,k,side,mode,v);
    for(int j=0;j<n;j++)out[j*stride]=v[j];
    for(int j=0;j<8;j++)p[j]=par[j];
    for(int i=0;i<7;i++){
        int key=(i+1)*n;
        if((!side&&i>=4)||(side&&i==3)){
            for(int j=0;j<n;j++)out[(key+j)*stride]=0.;
            continue;
        }
        p[i]=par[i]+eps*scale[i];
        single(index,p,node,s,k,side,mode,v);
        p[i]=par[i]-eps*scale[i];
        single(index,p,node,s,k,side,mode,w);
        p[i]=par[i];
        for(int j=0;j<n;j++)out[(key+j)*stride]=(v[j]-w[j])*(.5/eps);
    }
}
JOIN void combine(const double*left,const double*right,int R,double f,double*x,double*y){
    double a[4],b[4],c[4];
    for(int j=0;j<4;j++){
        a[j]=left[R*j];b[j]=right[R*j];c[j]=right[R*(j+5)];
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        double u=right[R*(10*i+4)],v=right[R*(10*i+9)];
        #pragma unroll
        for(int j=0;j<4;j++){
            u+=a[j]*right[R*(10*i+j)];v+=a[j]*right[R*(10*i+5+j)];
            if(i){
                double L=left[R*(4*i+j)];
                u+=b[j]*L;v+=c[j]*L;
            }
        }
        x[i]=u*f*1.e3;y[i]=v*f*1.e3;
    }
}
JOIN void fit(double*gram,double ridge,double*out){
    // Lower triangle, intercept first. Ridge is measured in micrometres
    // squared per unit scaled shape step.
    double u[7],H[7][7];
    for(int i=0;i<7;i++){
        int n=(i+1)*(i+2)/2;
        for(int j=0;j<=i;j++)H[i][j]=gram[n+1+j]+(i==j?ridge:0.);
        u[i]=-gram[n];
    }
    for(int i=0;i<7;i++){
        for(int j=0;j<=i;j++){
            double s=H[i][j];
            for(int k=0;k<j;k++)s-=H[i][k]*H[j][k];
            H[i][j]=i==j?sqrt(s):s/H[j][j];
        }
        for(int j=0;j<i;j++)u[i]-=H[i][j]*u[j];
        u[i]/=H[i][i];
    }
    for(int i=6;i>=0;i--){
        for(int j=i+1;j<7;j++)u[i]-=H[j][i]*u[j];
        u[i]/=H[i][i];
    }
    double value=gram[0],len=0.;
    for(int i=0;i<7;i++){
        value+=gram[(i+1)*(i+2)/2]*u[i];
        len+=u[i]*u[i];
        out[3+i]=u[i];
    }
    out[0]=value;out[1]=gram[0];out[2]=len;
}
} // namespace join
#ifndef __CUDACC__
extern "C" void transfer(const double*G,const double*par,const double*scale,const double*nodes,const double*sin,
                        int n,int mode,double eps,double*L,double*R,double*rows,double*z){
    using namespace join;
    int count=9*n;
    Frame c;c.init(par);c.export_z(G,z);
    for(int i=0;i<count;i++){
        int k=(i/n)%3;double s=sin[i/(3*n)];
        panel(G,par,scale,nodes+3*(i%n),s,k,0,mode,eps,count,L+i);
        panel(G+3,par,scale,nodes+3*(i%n),s,k,1,mode,eps,count,R+i);
        combine(L+i,R+i,count,par[7],rows+16*i,rows+16*i+8);
    }
}
extern "C" void local_step(double*gram,double ridge,double*out){join::fit(gram,ridge,out);}
#endif

