// Preserve three chief incidence factors, two marginal factors and
// exact F/C paraxial focus difference. Remaining degrees are released
// after real ray screening. For numerical seeding, not interval bounds.
struct Wave5{
    double phi,q,L,K,d,a;
    D5 void init(double n,double m,double N,double M,double z,double u,double B,double k){
        q=(N-1.)/(n-1.);d=(N-n)/((n-1.)*N);
        const double r=(M-1.)/(m-1.);
        const double p=(u-z)*r/B, t=(1.+z)*r/(B+k*z);
        K=k*m/M;L=1.-K*p;a=1.-K*t;phi=p+t-K*p*t;
    }
    D5 double evaluate(double u,double B,double s,double H,double w,double& den)const{
        const double xi=(B+d*((w-s)*H-1./q)/(1.-d*w))/u;
        den=phi*xi-a;
        return (L*xi+K)/den;
    }
};
struct Branch5{
    double n,m,u,z,B,k,r,goal,f;
    Wave5 a,b;
    D5 void waves(const double*d){
        n=d[1];m=d[4];
        a.init(n,m,d[0],d[3],z,u,B,k);
        b.init(n,m,d[2],d[5],z,u,B,k);
    }
    D5 double disparity(double w,double& dmin)const{
        const double H=(r+w)/(r+(1.+r)*w);double x,y;
        const double F=a.evaluate(u,B,n-1.,H,w,x),C=b.evaluate(u,B,n-1.,H,w,y);
        dmin=fmin(x,y);
        return F-C;
    }
    D5 int solve(const double*d,int clamp,int loosen,double *y)const{
        const double s=n-1.,A=B+k*z;
        if(!(u>1.e-4&&B>.1&&A>.4&&A<5.&&k>0.&&r>.001&&r<18.11*s/n))return 1;
        const double kap=u*6.2499/(s*f);
        if(!(kap<1.&&B*r>1.-B))return 2;
        double l=fmax(0.,(1.-B)*r/(B*r+B-1.)),h=(1./kap-1.)*r/(1.+r);
        if(!(h>l&&a.phi>0.&&b.phi>0.))return 3;
        const double Hmin=(r+h)/(r+(1.+r)*h);
        if(!(1.-a.d*h>0.&&1.+b.d*h*(1.-Hmin)/Hmin>0.&&Hmin-a.d*(1.-Hmin)>0.))return 4;
        double dl,dh;
        const double p=disparity(l,dl),q=disparity(h,dh);
        if(!(p>=q&&dl>0.&&dh>0.))return 5;
        const double allow=loosen?.014:.0999998/f;
        if(p< -allow||q>allow)return 6;
        if(!clamp&&(p<goal||q>goal))return 7;
        const double target=fmax(q,fmin(p,goal));
        if(p==target)h=l;else if(q==target)l=h;
        else for(int j=0;j<45;j++){
            double w=.5*(h+l),d0;
            double v=disparity(w,d0);
            if(v>target)l=w;else h=w;
        }
        double den;
        const double w=.5*(l+h),J=r+(1.+r)*w,H=(r+w)/J,g=(B-H)/u;
        const double actual=disparity(w,den);
        if(!(fabs(actual-target)<2.e-8&&den>0.))return 8;
        const double x=-u*w/r,t=r*r/J;
        y[0]=t/u;y[1]=fmax(g,0.);y[2]=k;y[3]=z;y[4]=A;
        y[5]=-x/s;y[6]=(u-x*(1.+r))/s;y[7]=(u-z)/((m-1.)*B);y[8]=(1.+z)/((1.-m)*A);
        y[9]=fabs(actual-target);
        y[10]=r;y[11]=w;y[12]=p;y[13]=q;y[14]=actual;y[15]=target;
        return 0;
    }
};
D5 int solve_angle5(const double*d,int clamp,int loose,double*y){
    Branch5 v;
    v.u=d[6];v.z=d[7];v.B=d[8];v.k=d[9];v.r=d[10];v.goal=d[11];v.f=d[12];
    v.waves(d);
    return v.solve(d,clamp,loose,y);
}
#ifdef __CUDACC__
extern "C" __global__ void angular_all5(const double*d,int N,int clamp,int loose,double*y,int* flag){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<N)flag[j]=solve_angle5(d+13*j,clamp,loose,y+16*j);
}
#else
extern "C" void angular_all5(const double*d,int N,int clamp,int loose,double*y,int* flag){
    for(int j=0;j<N;j++)flag[j]=solve_angle5(d+13*j,clamp,loose,y+16*j);
}
#endif
