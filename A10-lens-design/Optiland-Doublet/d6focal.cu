
// Exact d focal plane removes one independent equation.
// At the paraxial d focus (alpha,beta)=(0,1) forces C=-1 via det=1.
// Two freely selected arguments (X,T) then require no polynomial root.
struct DHGeometry{
    struct {double conditioning;}r;
    DRInterp I;
    double alpha[3],beta[3],X,T,A,low,xs[2],ts[2],gap;
    __device__ double gapEq(const double*g,double x,double t)const{
        DRFrame z;z.make(I,g,alpha,beta,x,t);
        return fma(z.p,z.d,-gap*z.h);
    }
    DHD int fixedGap(const double*g,int kind,double f){
        // h is quadratic in X and affine in T. p*d is quadratic in either.
        double center=kind?.5*(FOCAL_XL+FOCAL_XH):.5*(FOCAL_TL+FOCAL_TH);
        double radius=kind?.5*(FOCAL_XH-FOCAL_XL):.5*(FOCAL_TH-FOCAL_TL);
        double q[3];
        for(int i=0;i<3;i++){
            double y=center+radius*(i-1);
            q[i]=gapEq(g,kind?y:X,kind?T:y);
        }
        double a=.5*(q[0]+q[2])-q[1],b=.5*(q[2]-q[0]),c=q[1],roots[2];
        double scale=fmax(fabs(a),fmax(fabs(b),fabs(c)));
        if(!(scale>0.&&isfinite(scale)))return 0;
        a/=scale;b/=scale;c/=scale;
        int nr=0;
        if(fabs(a)<1.e-14){
            if(fabs(b)>1.e-14)roots[nr++]=-c/b;
        }else{
            double disc=fma(-4.*a,c,b*b);
            if(disc<0.)return 0;
            double s=-.5*(b+copysign(sqrt(disc),b));
            roots[nr++]=s/a;
            if(disc>0.&&s)roots[nr++]=c/s;
        }
        int n=0;
        for(int i=0;i<nr;i++){
            double y=roots[i];
            if(!(fabs(y)<=1.00000001))continue;
            double v=fma(radius,y,center),x=kind?v:X,t=kind?T:v;
            if(!(t*f>=2.))continue;
            double geo[8];DRFrame z;z.make(I,g,alpha,beta,x,t);z.eval(geo);
            r.conditioning=low=fabs(z.d);
            if(!(geo[5]*f>1.e-6&&geo[6]*f>=2.&&geo[7]>0.&&fabs(geo[5]-gap)<1.e-7))continue;
            if(!isfinite(geo[0]+geo[1]+geo[2]+geo[3]+geo[4]+geo[5]+geo[6]+geo[7]))continue;
            xs[n]=x;ts[n]=t;++n;
        }
        return n;
    }
    __device__ static unsigned hash(unsigned u){
        u^=u>>16;u*=0x7feb352du;u^=u>>15;u*=0x846ca68bu;u^=u>>16;return u;
    }
    __device__ static double unit(unsigned u){return (hash(u)+.5)*2.3283064365386962890625e-10;}
    DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int kind){
        double f=b.f,u=f*b.M.a-b.axis;
        Matrix6 F=b.F,C=b.C;
        F.space(u);C.space(u);
        alpha[0]=F.a;alpha[1]=0.;alpha[2]=C.a;
        beta[0]=F.b/f;beta[1]=1.;beta[2]=C.b/f;
        bool same=true;
        for(int k=0;k<6;k++)same&=base[k]==g[k];
        I.init(g+3);
        r.conditioning=1.;
        if(!(isfinite(I.u+I.v+I.z)))return 0;
        X=o[0]*f;T=o[4]/f;gap=o[5]/f;
        if(!same){
            // Identical virtual radiation for all catalogue pairs, two ways to choose a point.
            unsigned s=FOCAL_SEED;
            for(int j=0;j<6;j++)s=hash(s^(unsigned)__double_as_longlong(g[j]));
            if(FOCAL_GMIN>0.){
               gap*=FOCAL_GMIN*exp(unit(s+3181u)*log(FOCAL_GMAX/FOCAL_GMIN));
               X*=DR_SCALE_X;T*=DR_SCALE_T;
            }else if(kind){
               double a=unit(s+0x1b873593u),e=unit(s+0x9e3779b9u);
               X=FOCAL_XL+(FOCAL_XH-FOCAL_XL)*a;
               T=FOCAL_TL*exp(e*log(FOCAL_TH/FOCAL_TL));
            }else{X*=DR_SCALE_X;T*=DR_SCALE_T;}
            for(int j=0;j<3;j++)if(j!=1){
                alpha[j]*=DR_ZFAC;beta[j]=1.+(beta[j]-1.)*DR_UFAC;
            }
#ifdef DR_GC_TABLE
            const double change[2][5]=DR_GC_TABLE;
            const double*delta=change[b.ordinal];
            for(int j=0;j<3;j++)if(j!=1){
                alpha[j]+=DR_GC*delta[j/2];
                beta[j]+=DR_GC*delta[2+j/2];
            }
#endif
        }
        if(FOCAL_GMIN>0.)return fixedGap(g,kind,f);
        if(!(T*f>=2.))return 0;
        DRFrame z;z.make(I,g,alpha,beta,X,T);
        double geo[8];
        z.eval(geo);
        r.conditioning=low=fabs(z.d);
        if(!(geo[5]*f>1.e-6&&geo[6]*f>=2.&&geo[7]>0.))return 0;
        for(int i=0;i<8;i++)if(!isfinite(geo[i]))return 0;
        xs[0]=X;ts[0]=T;
        return 1;
    }
    DHD bool recover(int j,const DHRef&b,const double*g,double*S,double&df,double&dp){
        DRFrame z;z.make(I,g,alpha,beta,xs[j],ts[j]);
        z.eval(S);
        const double f=b.f;
        for(int i=0;i<4;i++){S[i]/=f;S[i+4]*=f;}
        S[8]=6.25;S[9]=f;
        df=dp=0.;
        for(int i=0;i<3;i++){
            Matrix6 M=train6(S,g[i],g[i+3]);
            if(i==1){df=fabs(1.+M.c*f);A=M.a;}
            M.space(S[7]);
            dp=fmax(dp,fmax(fabs(M.a-alpha[i]),fabs(M.b/f-beta[i])));
        }
        return df<2.e-7&&dp<2.e-7&&isfinite(dp+df+A);
    }
};

