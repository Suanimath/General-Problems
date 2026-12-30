// Invert physical Gaussian height, two axial momenta, Petzval,
// first-order longitudinal and transverse colour simultaneously.
// The chromatic targets are multiplied by V2; q=V2/V1.
struct Cubic5 {
    double n,m,q,u,z,A,P,Z,U;
    D5 void polynomial(double *coef,double *D,double &E,double &xi)const{
        double tau=z/(1.+z/m);
        E=(1.+u)+Z-u*U-q*u;
        D[0]=-tau*Z;D[1]=(q*tau-m*A)/n;
        xi=tau*E+u+1.-m*A*(P+u/n);
        double H[3]={-u*D[0],D[0]-u*D[1]+xi,D[1]};
        double K[3]={-u*u*D[0],u*(D[0]-u*D[1]),u*D[1]+xi/n};
        double T[2]={E*D[0]+xi*Z,E*D[1]-xi*q/n};
        for(int i=0;i<4;i++)coef[i]=0.;
        for(int i=0;i<2;i++){
            double q3=((u-z)*D[i]+tau*T[i])/A;
            double L=u*(u+1.)*D[i]+z*(T[i]-(u+1.)*D[i]);
            for(int j=0;j<3;j++)coef[i+j]+=(Z*H[j]-q*K[j])*q3+L*H[j];
        }
    }
    D5 bool back(double x,double D,double E,double xi,double *w)const{
        if(!(fabs(D)>1.e-14))return false;
        const double r=xi/D,v=1.+r,Q2=v*x-u;
        if(!(fabs(Q2)>1.e-13))return false;
        const double h=-r/Q2,H=(x-u)/Q2;
        const double T=E+r*(Z-q*x/n);
        const double Q3=(u-z+z*T/(1.+z/m))/A;
        if(!(fabs(Q3)>1.e-13))return false;
        const double k=T/((1.+z/m)*Q3),B=A-k*z,g=(B-H)/u;
        if(!(fabs(B)>1.e-9&&fabs(h)+fabs(k)+fabs(g)<1.e6))return false;
        const double b=h+g*v,Q4=(1.+z)/A;
        double err=fabs(u-B*Q3-z)+fabs(x-H*Q2-u)+fabs(B*v-b*u-1.);
        const double K=u*H-h*x*x/n,L=h*(u-x/n);
        err+=fabs(q*K-B*(u+1.)-k*z*(1.+z/m)-Z);
        err+=fabs(q*L-b*(u+1.)-k*(1.+b*z)*(1.+z/m)/B-U);
        err+=fabs((Q2-x)/n+(Q3+Q4)/m-P);
        w[0]=h;w[1]=g;w[2]=k;w[3]=z;w[4]=A;
        w[5]=-x/(n-1.);w[6]=Q2/(1.-n);w[7]=Q3/(m-1.);w[8]=Q4/(1.-m);
        w[9]=err;
        return err<5.e-8;
    }
    D5 int solve(double limit,double *out)const{
        if(!(fabs(u)>1.e-10&&A>1.e-7&&fabs(1.+z/m)>1.e-10))return 0;
        double p[4],D[2],E,xi;
        polynomial(p,D,E,xi);
        double c[2],r[3];int k=0;
        double a=3.*p[3],b=2.*p[2],t=p[1],disc=b*b-4.*a*t;
        if(disc>0.){
            double d=-.5*(b+copysign(sqrt(disc),b));
            if(a!=0.&&fabs(d/a)<limit)c[k++]=d/a;
            if(d!=0.&&fabs(t/d)<limit)c[k++]=t/d;
            if(k==2&&c[0]>c[1]){double temp=c[0];c[0]=c[1];c[1]=temp;}
        }
        int count=d5isolate<3>(p,c,k,limit,r),z0=0;
        for(int j=0;j<count;j++)if(back(r[j],D[0]+D[1]*r[j],E,xi,out+z0*10))z0++;
        return z0;
    }
};
D5 int cubic_one5(const double*d,double limit,double*w){
    Cubic5 c={d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8]};
    return c.solve(limit,w);
}
#ifdef __CUDACC__
extern "C" __global__ void cubic_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<N)count[j]=cubic_one5(d+9*j,limit,w+30*j);
}
#else
extern "C" void cubic_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    for(int j=0;j<N;j++)count[j]=cubic_one5(d+9*j,limit,w+30*j);
}
#endif

