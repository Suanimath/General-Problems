// Alternative coordinate r = v-1. Full catalog and CPU/GPU share
// identical code. Mode 1 instead fixes B, u, z, k and primary colour.
struct Reciprocal5 {
    double n,m,q,u,z,A,P,Z,U;
    D5 bool back(double x,double r,double Q3,double k,double* w)const{
        const double v=1.+r,Q2=v*x-u;
        if(!(fabs(Q2)>1.e-14))return false;
        const double h=-r/Q2,H=(x-u)/Q2;
        const double B=A-k*z,g=(B-H)/u;
        if(!(fabs(B)>1.e-10&&fabs(h)+fabs(k)+fabs(g)<1.e6))return false;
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
    D5 int cubic(double limit,double *out)const{
        if(!(fabs(u)>1.e-11&&A>1.e-8&&fabs(1.+z/m)>1.e-10))return 0;
        double tau=z/(1.+z/m);
        double E=(1.+u)+Z-u*U-q*u;
        double d=(q*tau-m*A)/n;
        if(!(fabs(d)>1.e-14))return 0;
        // X(r) = x*r = a + b*r
        double a=(tau*E+u+1.-m*A*(P+u/n))/d,b=tau*Z/d;
        double T[2]={E-q*a/n,Z-q*b/n};
        double C[3]={a,a+b-u,b};
        double N[3]={a*a/n,a*(2.*b/n-u),b*(b/n-u)};
        double p[4]={0.,0.,0.,0.};
        for (int j=0;j<2;j++){
            double Q=((j?0.:u-z)+tau*T[j])/A;
            // S = q(K-u)*Q
            double S=(Z-q*u)*Q+(j?0.:(u+1.)*(u-z))+z*T[j];
            for(int l=0;l<3;l++)p[j+l]+=S*C[l]-q*Q*N[l];
        }
        double c[2],r[3];int k=0;
        double aa=3.*p[3],bb=2.*p[2],t=p[1],disc=bb*bb-4.*aa*t;
        if(disc>0.){
            double v=-.5*(bb+copysign(sqrt(disc),bb));
            if(aa!=0.&&fabs(v/aa)<limit)c[k++]=v/aa;
            if(v!=0.&&fabs(t/v)<limit)c[k++]=t/v;
            if(k==2&&c[0]>c[1]){double l=c[0];c[0]=c[1];c[1]=l;}
        }
        int count=d5isolate<3>(p,c,k,limit,r),nn=0;
        if(Z==0.&&p[1]!=0.){
            r[0]=-p[0]/p[1];count=fabs(r[0])<limit;
        }
        for(int j=0;j<count;j++){
            double v=r[j],tt=T[0]+v*T[1],Q3=(u-z+tau*tt)/A;
            if(!(fabs(v)>1.e-13&&fabs(Q3)>1.e-13))continue;
            double x=a/v+b,thick=tt/((1.+z/m)*Q3);
            if(back(x,v,Q3,thick,out+nn*10))nn++;
        }
        return nn;
    }
    D5 int quadratic(double limit,double *out)const{
        // "P" slot holds B. A is still A, k is either recovered or
        // passed by the caller via a separate entry point.
        if(!(fabs(z)>1.e-11))return 0;
        return rear(P,(A-P)/z,limit,out);
    }
    D5 int rear(double B,double k,double limit,double *out)const{
        if(!(fabs(u)>1.e-11&&A>1.e-8&&fabs(B)>1.e-9))return 0;
        double Q3=(u-z)/B;
        double diff=k*(1.+z/m),T=Q3*diff;
        double L=(1.+u)+Z-u*U-q*u-T;
        double K=(Z+B*(1.+u)+z*diff)/q,w=K-u;
        double a=q*w-L,b=n*L*K-w*(n*Z+q*u),c=n*w*u*Z;
        double disc=b*b-4.*a*c;
        if(!(disc>=0.))return 0;
        double d=-.5*(b+copysign(sqrt(disc),b)),roots[2];
        int count=0,nn=0;
        if(a!=0.&&fabs(d/a)<limit)roots[count++]=d/a;
        if(d!=0.&&fabs(c/d)<limit&&disc>0.)roots[count++]=c/d;
        for(int j=0;j<count;j++){
            double x=roots[j],den=q*x/n-Z;
            if(!(fabs(den)>1.e-13))continue;
            double r=L/den,Q2=(1.+r)*x-u;
            Reciprocal5 t=*this;
            t.P=(Q2-x)/n+(Q3+(1.+z)/A)/m;
            if(t.back(x,r,Q3,k,out+10*nn))nn++;
        }
        return nn;
    }
};
D5 int recip_one5(const double*d,int mode,double limit,double*w){
    Reciprocal5 t={d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8]};
    if(mode==1){
        double B=t.A,k=t.P;
        t.A=B+k*t.z;
        return t.rear(B,k,limit,w);
    }
    return t.cubic(limit,w);
}
#ifdef __CUDACC__
extern "C" __global__ void recip_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<N)count[j]=recip_one5(d+9*j,mode,limit,w+30*j);
}
#else
extern "C" void recip_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    for(int j=0;j<N;j++)count[j]=recip_one5(d+9*j,mode,limit,w+30*j);
}
#endif
