// Alternative DHGeometry body. The front form is complete. For the rear
// lens, K,U and the centre position replace K,U,V, including local V==0.
// Centre = physical distance from vertex 3 to centre of sphere 4 in mm.
    double centre;
    DHD bool rear(double g,double m,double C,Lens6B& lens,double& height) const {
        const double y=L.a+g*L.c,ell=L.b+g*L.d;
        const double M=m*(y*back.u-ell*back.k);
        const double R=back.k+y*(L.c-C),D=C*M-R;
        if(!(fabs(M)>1.e-10&&fabs(y)>1.e-9&&D>0.))return false;
        lens.t=M*M/D;
        height=y+M*(R/D);
        if(!(height>.1&&height<200.&&lens.t>=2.&&lens.t<5.e4))return false;
        const double z=m*R/M;
        lens.left=(L.c-z)/((m-1.)*y);
        lens.right=(z-C)/((1.-m)*height);
        if(!(fabs(lens.left)<1.&&fabs(lens.right)<1.&&fabs(lens.right)>1.e-12))return false;
        return fabs(lens.t+1./lens.right-centre)<1.e-8*(1.+fabs(centre));
    }
    DHD int construct(const DHRef& b,const double* base,const double* g,
                      int family,double shift,double bias){
        if(!targets(b,base,g,family,shift,bias))return 0;
        const double n=g[1],m=g[4],C=b.M.c;
        if(!first.inverse(front,front.det(),n))return 0;
        L={1.,0.,0.,1.};first.apply(L,n);
        bool same=true;
        for(int k=0;k<6;k++)same&=g[k]==base[k];
        centre=same||BRANCH_USE_REF?b.centre:BRANCH_CENTRE;
        const double h=L.a,k=L.b,p=L.c,v=L.d;
        const double K=back.k,U=back.u;
        const double M0=m*(h*U-k*K),M1=m*(p*U-v*K);
        const double l0=M0+(m-1.)*h,l1=M1+(m-1.)*p;
        const double r0=K+h*(p-C),r1=p*(p-C);
        // M*(M+(m-1)y) + centre*(mR-CM) = 0. In particular, a
        // concentric rear lens only requires l0+l1*g=0; M=0 is spurious.
        double roots[2];int count=0;
        if(centre==0.){
            if(l1!=0.)roots[count++]=-l0/l1;
        }else{
            const double c0=M0*l0+centre*(m*r0-C*M0);
            const double c1=M0*l1+M1*l0+centre*(m*r1-C*M1);
            const double c2=M1*l1;
            const double disc=c1*c1-4.*c2*c0;
            if(!(disc>=0.&&isfinite(disc)))return 0;
            const double q=-.5*(c1+copysign(sqrt(disc),c1));
            if(c2!=0.)roots[count++]=q/c2;
            if(q!=0.&&disc!=0.)roots[count++]=c0/q;
        }
        int found=0;
        for(int i=0;i<count;i++){
            const double x=roots[i];
            if(!(x>=1.e-6&&x<5.e4))continue;
            Lens6B B;double h2;
            if(!rear(x,m,C,B,h2))continue;
            gap[found++]=x;
        }
        return found;
    }
    DHD int solve(const DHRef& b,const double*,const double* base,const double* g,int family){
        bool same=true;
        for(int k=0;k<6;k++)same&=g[k]==base[k];
        return construct(b,base,g,family,same?0.:BRANCH_SHIFT,same?0.:BRANCH_BIAS);
    }
    DHD bool recover(int i,const DHRef& b,const double* G,double*S,double&df,double&dp){
        Lens6B B;
        if(!rear(gap[i],G[4],b.M.c,B,A))return false;
        S[0]=first.left;S[1]=first.right;S[2]=B.left;S[3]=B.right;
        S[4]=first.t;S[5]=gap[i];S[6]=B.t;
        S[7]=b.axis+(A-b.M.a)*b.f;S[8]=6.25;S[9]=b.f;
        Form6B t1,t2;
        Matrix6 M=direct6B(S,G,t1,t2);
        df=fmax(100.*fabs(M.c-b.M.c),fabs(M.a-A));
        df=fmax(df,fabs(S[6]+1./S[3]-centre)/(1.+fabs(centre)));
        dp=fmax(transfer_error,front.diff(t1));
        dp=fmax(dp,fmax(100.*fabs(back.k-t2.k),fabs(back.u-t2.u)));
        // Check the singular-chart identity independently by moving the
        // measured second form to its physical entry plane.
        if(centre==0.){
            Matrix6 H=L;H.space(gap[i]);
            Form6B local=t2.local(H);
            dp=fmax(dp,fmax(.01*fabs(local.w),fabs(local.u+(G[4]-1.)/G[4])));
            if(!local.finite())return false;
        }
        return t1.finite()&&t2.finite()&&isfinite(M.c+M.a+S[7])&&df<1.e-8&&dp<1.e-8;
    }
};
