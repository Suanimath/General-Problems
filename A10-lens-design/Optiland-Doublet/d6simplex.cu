// Allocate the exact slope energy to glass 1, air and glass 2. The
// air share is the residual control. It has a rational mixed-colour
// defect whose numerator and derivative numerator are both quadratic.
DHD void roots6S(double a,double b,double c,double*T,int&N){
    double disc=fma(-4.*a,c,b*b);
    if(!(disc>=0.))return;
    double w=-.5*(b+copysign(sqrt(disc),b));
    if(a!=0.)T[N++]=w/a;
    if(w!=0.&&disc!=0.)T[N++]=c/w;
}
struct DHGeometry{
    struct {double conditioning;}r;
    double A,C,t1,E,K,L,alpha,gap[2],thick[2],height[2],slope[2],low,defect[2],trans[2];
    DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int family){
        bool self=true;
        for(int k=0;k<6;k++)self&=base[k]==g[k];
        DM4 orig;orig.compute(o,base);
        double n=g[1],m=g[4],x=(g[0]-g[2])/(n-1.),y=(g[3]-g[5])/(m-1.);
        r.conditioning=fabs(x-y)/(x+y);
        if(!(r.conditioning>1.e-10&&y>0.))return 0;
        double delta=b.goal[1]-b.goal[2],fc=orig.lateral(base,0)-orig.lateral(base,2);
        C=b.M.c;
        t1=self?o[4]:SIMPLE_T1;
        A=self?b.M.a:SIMPLE_A;
        E=self?A*C-orig.k-orig.l:SIMPLE_E/b.f;
        alpha=self?sq6(b.height[1]-1.)/(E*t1):SIMPLE_ALPHA;
        low=E;
        double z=(1.-alpha)*E,total=A*C-E;
        if(!(alpha>0.&&alpha<1.&&z>0.))return 0;
        K=(delta-y*total)/(x-y);L=total-K;
        int nr=0;
        #pragma unroll 1
        for(int side=-1;side<=1;side+=2){
            double h=1.+side*sqrt(alpha*E*t1);
            if(!(h>.02)||(self&&(b.height[1]-1.)*side<0.))continue;
            double p=(K+alpha*E)/h;
            if(!(fabs(p)>1.e-9))continue;
            // air-edge scale, t2=(D-R u)^2/[z(1-u)]
            double D=A-h,G=z/(p*p),R=G*p;
            double k=t1/n,v=(1.+p*k)/h;
            double first=(t1*p-h+1.)/n,goal=(fc-x*first)/y;
            double a=D+m*(h*goal-k*L),w=-p+m*(p*goal-v*L);
            double N0=C*D*D-z*a;
            double N1=-2.*C*D*R+z*(a-w*G);
            double N2=C*R*R+z*w*G;
            double B0=z*m*h,B1=z*m*(R-h),B2=-z*m*R;
            double values[16];int nv=0;
            values[nv++]=self?o[5]/G:SIMPLE_BETA;
            if(!self&&family){
                roots6S(N2,N1,N0,values,nv);
                roots6S(N2*B1-N1*B2,2.*(N2*B0-N0*B2),N1*B0-N0*B1,values,nv);
                // A boundary is necessary when the ideal stationary point
                // makes the second centre too thin. Give a positive margin.
                roots6S(R*R,2.0001*z-2.*D*R,D*D-2.0001*z,values,nv);
                values[nv++]=.002;
                values[nv++]=.5;
                values[nv++]=.95;
            }
            double best=1.e50;
            #pragma unroll 1
            for(int j=0;j<nv;j++){
                double u=values[j],q=u*G,h2=h+u*R;
                if(!(u>0.&&u<1.&&q>=1.e-6&&h2>.02))continue;
                double t=sq6(A-h2)/(z*(1.-u));
                if(!(t>=2.&&isfinite(t)&&t<1.e6))continue;
                double defectU=((N2*u+N1)*u+N0)/((B2*u+B1)*u+B0);
                double value=fabs(defectU);
                if(value<best){
                    best=value;gap[nr]=q;thick[nr]=t;height[nr]=h;slope[nr]=p;
                    defect[nr]=defectU;trans[nr]=goal;
                }
            }
            if(best<1.e49)nr++;
        }
        return nr;
    }
    DHD bool recover(int j,const DHRef&b,const double*g,double*S,double&df,double&dp){
        double n=g[1],m=g[4],x=gap[j],t=thick[j],h=height[j],p=slope[j],y=h+x*p;
        double a=n*(h-1.)/t1,w=m*(A-y)/t;
        S[0]=-a/(n-1.);S[1]=(a-p)/((1.-n)*h);
        S[2]=(p-w)/((m-1.)*y);S[3]=(w-C)/((1.-m)*A);
        S[4]=t1;S[5]=x;S[6]=t;
        S[7]=b.axis+(A-b.M.a)*b.f;S[8]=6.25;S[9]=b.f;
        Matrix6 M=train6(S,n,m);
        double energy=sq6(h-1.)/t1+x*p*p+sq6(A-y)/t;
        df=fmax(fabs(M.a-A),100.*fmax(fabs(M.c-C),fabs(energy-E)));
        DM4 test;test.compute(S,g);
        dp=fmax(100.*fmax(fabs(K-test.k),fabs(L-test.l)),fabs(test.u-trans[j]-defect[j]));
        return df<2.e-8&&dp<1.e-8&&isfinite(df+dp+S[0]+S[1]+S[2]+S[3]);
    }
};
