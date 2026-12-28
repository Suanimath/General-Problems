// L1/f, L2/f and L3/f provide a positive initial geometry. Choose
// the direction in air by cancelling the first spectral derivative
// of the exact axial generating function at these trial lengths.
namespace bias {
struct Face {
    double b,db;
    MC bool init(double p,double w,double sign,double other,double z,double dp,double dw){
        double P=p-other,W=w-z;
        double K=copysign(sqrt(P*P+W*W),sign);
        if(!(W*K>0.))return false;
        double t=1./(W+K);
        b=-P*t;db=-(dp+b*((P*dp+W*dw)/K+dw))*t;
        return true;
    }
};
MC bool choose(const double*g,double*z,const double*s,int mode,double*trace){
    const double rho=z[0],f=z[1],e=z[5],q=rho/f;
    double n=g[1],m=g[4],v=(n-1.)/(g[0]-g[2]),u=(m-1.)/(g[3]-g[5]),R=u/v;
    double x=z[2],h=z[4],r=z[6]/rho-1.;
    double a=.25+.72*s[0],E=(a-1.)/x;
    double d=fmin(.12,.18*a*(1.-R)*(1.-R)/R);
    double G=d*(.005+.995*s[1]*s[1]),U=.014+.6*s[2];
    double B=a*(R-1.)+r*G;
    // Include X in the terminal height convention of the chromatic
    // deformation only via p4. The colour derivative has no air term.
    double C=R*x*(1.-a)/n+r*(a+h*U)-h*h*U/m-2.*u*z[8]/(q*rho);
    double disc=B*B+4.*G*C;
    if(!(disc>0.))return false;
    double den=B+copysign(sqrt(disc),B);
    if(fabs(den)<1.e-11)return false;
    double y=-2.*C/den;
    if(s[3]>.94&&G>1.e-10)y=.5*den/G;
    if(!(fabs(y*q)<.90&&y*(R-1.)>0.))return false;
    double p1=x*q,w1=sqrt(n*n-p1*p1),p3=h*q,w3=sqrt(m*m-p3*p3);
    double p4=r*q,w4=sqrt(1.-p4*p4);
    Face s1,s4;
    if(!s1.init(p1,w1,1.,0.,1.,0.,0.)||!s4.init(p4,w4,-1.,p3,w3,0.,0.))return false;
    double j=(g[0]-g[2]),k=(g[3]-g[5]),A=rho*a;
    double p=y*q;
    for(int it=0;it<=4;it++){
        Face s2,s3;
        if(!(fabs(p)<.92&&p*(R-1.)>0.))return false;
        double w=sqrt(1.-p*p);
        if(!s2.init(p,w,-1.,p1,w1,1.,-p/w)||!s3.init(p3,w3,1.,p,w,-1.,p/w))return false;
        double b=A+f*G*p;
        double F=j*(p1*p1/(n+w1)*f*E-s1.b*rho+s2.b*A)
                +k*(p3*p3/(m+w3)*f*U-s3.b*b+s4.b*(b+f*U*p3))-z[8];
        double dF=j*s2.db*A+k*((s4.b-s3.b)*G*f-s3.db*b);
        if(trace){trace[0]=E;trace[1]=G;trace[2]=U;trace[3+it]=F;}
        if(mode==1||fabs(F)<1.e-14){z[3]=p/q;return true;}
        if(!(fabs(dF)>1.e-10))return false;
        p-=F/dF;
    }
    return false;
}
}
#ifndef __CUDACC__
extern "C" void steer(const double*g,double*z,const double*s,int N,double*out,int*mask,int mode){
    for(int i=0;i<N;i++)mask[i]=bias::choose(g+6*i,z+9*i,s+4*i,mode,out+8*i);
}
#endif

