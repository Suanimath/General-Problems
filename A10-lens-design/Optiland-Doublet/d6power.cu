
// D6 field-curvature invariant after polarizing the glass response.
// The first element and K1,K2,U1,U2 come from d6mixed. A and t2 vary.
// This alternative body starts after the first D-line columns h,p,k,v.
// P1 = (Phi11 + Phi12)/n exactly in air, even for a thick first lens.
        double P1=-(p/n+sq6(h-1.)/t1)/h;
        double P2=power_target-P1,k=t1/n;
        const double m0=m*(h*req.u-k*req.l),m1=m*(p*req.u-v*req.l);
        const double r0=req.l+h*(p-C),r1=p*(p-C);
        const double d0=C*m0-r0,d1=C*m1-r1;
        const double beta=m1/m-p+C;
        // A D = y D + M R. The apparent cubic has a removable
        // factor y and never needs to be assembled.
        double a0=P2*(h*d0+m0*r0)-(p-C)*d0/m-beta*r0;
        double a1=P2*(p*d0+h*d1+m0*r1+m1*r0)-(p-C)*d1/m-beta*r1;
        double a2=P2*(p*d1+m1*r1);
        double disc=fma(a1,a1,-4.*a2*a0);
        low=disc/(a1*a1+fabs(4.*a2*a0)+1.e-44);
        if(!(disc>=0.))return 0;
        double q=-.5*(a1+copysign(sqrt(disc),a1));
        int count=0;
        for(int i=0;i<2;i++){
           if((!i&&a2==0.)||(i&&(q==0.||disc==0.)))continue;
           double x=i?a0/q:q/a2;
           double y=h+p*x,M=m0+m1*x,R=r0+r1*x,D=C*M-R;
           if(!(D>0.&&x>=1.e-6&&y>.02))continue;
           double t=M*M/D,J=y+M*(R/D);
           if(!(J>.02&&t>=2.&&isfinite(t+x+y+J)))continue;
           gap[count]=x;thick[count]=t;varA[count]=J;count++;
        }
        return count;
    }
    DHD bool recover(int i,const DHRef&b,const double*g,double*S,double&df,double&dp){
        double n=g[1],m=g[4],x=gap[i],t=thick[i],y=h+x*p;
        A=varA[i];
        double a=n*(h-1.)/t1,z=m*(A-y)/t;
        S[0]=-a/(n-1.);S[1]=(a-p)/((1.-n)*h);
        S[2]=(p-z)/((m-1.)*y);S[3]=(z-C)/((1.-m)*A);
        S[4]=t1;S[5]=x;S[6]=t;
        S[7]=b.axis+(A-b.M.a)*b.f;S[8]=6.25;S[9]=b.f;
        Matrix6 M=train6(S,n,m);
        double Petz=(1.-1./n)*(S[0]-S[1])+(1.-1./m)*(S[2]-S[3]);
        df=fmax(fabs(M.a-A),100.*fmax(fabs(M.c-C),fabs(Petz-power_target)));
        DM4 test;test.compute(S,g);
        dp=fmax(100.*fmax(fabs(req.k-test.k),fabs(req.l-test.l)),
                      fmax(fabs(req.t-test.t),fabs(req.u-test.u)));
        return df<1.e-8&&dp<1.e-9&&isfinite(df+dp+S[0]+S[1]+S[2]+S[3]+S[7]);
    }
};

