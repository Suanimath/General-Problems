// Polarize the axial response with the independent input (0,1).
// Fix BOTH first-row chromatic derivatives at Gaussian focus. No other
// code in the optimizer needs to assume an achromatic or a thin lens.
struct DM4 {
    double k,l,t,u;
    DHD void compute(const double*S,const double*G){
        double n=G[1],m=G[4];
        Matrix6 M={1.,0.,0.,1.};
        M.glass((n-1.)*S[0],S[4]/n,(1.-n)*S[1]);
        k=M.a*M.c-sq6(M.a-1.)/S[4];
        t=M.b*M.c-(M.a-1.)*M.b/S[4];
        M.space(S[5]);
        double h=M.a,b=M.b,p=M.c;
        M.glass((m-1.)*S[2],S[6]/m,(1.-m)*S[3]);
        l=M.a*M.c-h*p-sq6(M.a-h)/S[6];
        u=M.b*M.c-b*p-(M.a-h)*(M.b-b)/S[6];
    }
    __device__ double lateral(const double*G,int w)const{
        return t*(G[w]-G[1])/(G[1]-1.)+u*(G[3+w]-G[4])/(G[4]-1.);
    }
};
struct DHGeometry{
    struct DMPivot{double conditioning;}r;
    DM4 req;
    int mode;
    double t1,A,C,h,p,v,gap[2],thick[2],low;
    DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int family){
        mode=family;
        t1=o[4];A=b.M.a;C=b.M.c;
        double n=g[1],m=g[4];
        double a=(g[0]-n)/(n-1.),d=(g[2]-n)/(n-1.);
        double e=(g[3]-m)/(m-1.),f=(g[5]-m)/(m-1.);
        DM4 orig;orig.compute(o,base);
        double K=b.goal[1],L=b.goal[2],T=orig.lateral(base,0),U=orig.lateral(base,2);
        if(mode){
            double det=a*f-d*e;
            r.conditioning=fabs(det)/(fabs(a*f)+fabs(d*e)+1.e-44);
            if(!(r.conditioning>2.e-11))return 0;
            req.k=(f*K-e*L)/det;req.l=(a*L-d*K)/det;
            req.t=(f*T-e*U)/det;req.u=(a*U-d*T)/det;
        }else{
            // Preserve overall energy and the front transverse response
            // while matching the two primary F-C derivatives.
            double x=a-d,y=e-f,S=orig.k+orig.l;
            r.conditioning=fabs(x-y)/(fabs(x)+fabs(y)+1.e-44);
            if(!(r.conditioning>2.e-11&&fabs(y)>1.e-12))return 0;
            req.k=(K-L-y*S)/(x-y);req.l=S-req.k;
            req.t=orig.t;req.u=(T-U-x*req.t)/y;
        }
        double Z=n*req.t;
        if(!(fabs(1.+Z)>1.e-9))return 0;
        h=(1.+t1*req.k)/(1.+Z);
        p=(req.k+Z*Z/t1)/(1.+Z);
        if(!(h>.02))return 0;
        v=(1.+p*t1/n)/h;
        double D=A-h,P=A*C-req.l-h*p;
        double aa=D+m*(h*req.u-t1/n*req.l),bb=-p+m*(p*req.u-v*req.l);
        double a0=aa*P-C*D*D,a1=bb*P-aa*p*p+2.*C*D*p,a2=-p*p*(bb+C);
        double disc=fma(a1,a1,-4.*a2*a0);
        low=disc/(a1*a1+fabs(4.*a2*a0)+1.e-44);
        if(!(disc>=0.))return 0;
        double q=-.5*(a1+copysign(sqrt(disc),a1));
        int count=0;
        for(int i=0;i<2;i++){
           if((!i&&a2==0.)||(i&&(q==0.||disc==0.)))continue;
           double x=i?a0/q:q/a2;
           double y=h+x*p,t=(aa+bb*x)/C;
           if(!(x>=1.e-6&&y>.02&&t>=2.&&isfinite(t+x+y)))continue;
           gap[count]=x;thick[count]=t;count++;
        }
        return count;
    }
    DHD bool recover(int i,const DHRef&b,const double*g,double*S,double&df,double&dp){
        double n=g[1],m=g[4],x=gap[i],t=thick[i],y=h+x*p;
        double a=n*(h-1.)/t1,z=m*(A-y)/t;
        S[0]=-a/(n-1.);S[1]=(a-p)/((1.-n)*h);
        S[2]=(p-z)/((m-1.)*y);S[3]=(z-C)/((1.-m)*A);
        S[4]=t1;S[5]=x;S[6]=t;
        S[7]=b.axis;S[8]=6.25;S[9]=b.f;
        Matrix6 M=train6(S,n,m);
        df=fmax(fabs(M.a-A),100.*fabs(M.c-C));
        DM4 test;test.compute(S,g);
        dp=fmax(100.*fmax(fabs(req.k-test.k),fabs(req.l-test.l)),
                      fmax(fabs(req.t-test.t),fabs(req.u-test.u)));
        return df<1.e-8&&dp<1.e-9&&isfinite(df+dp+S[0]+S[1]+S[2]+S[3]);
    }
};
