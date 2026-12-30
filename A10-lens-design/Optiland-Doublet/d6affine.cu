// A thick air-spaced pair. On fixing the front lens and air gap,
// all rear lenses at the d-line focal locus are affine in (L,c3*L)
// as viewed by any of the three first-row detectors. Length unit f.
struct DHGeometry {
    struct { double conditioning; }r;
    double x,y,T,gap,B,m,eta,f,A,low,sol[3][8];
    int nsol;
    __device__ Matrix6 front(double a)const{
        Matrix6 p={1.,0.,0.,1.};
        p.glass((a-1.)*x,T/a,(1.-a)*y);p.space(gap);return p;
    }
    __device__ void add(double L,double Y,const double*g,const double*target,bool self){
        if(!(fabs(L)>1.e-10&&nsol<3))return;
        double z=Y/L,W=m+B*z;
        double t=L/(1.-W),V=B+eta*L-t,w=W/V;
        if(!(t*f>=2.&&V>0.&&isfinite(w+z+t+V)))return;
        // Guardrails limit only non-reference search. The envelope is not
        // a certificate for curved-ray image quality or the competition.
        if(!self&&(!(V>=AF_VMIN&&V<=4.&&t<6.&&fabs(w)<8.&&fabs(z)<9.)))return;
        double d=0.,a=0.;
        for(int i=0;i<=2;i+=2){
            Matrix6 p=front(g[i]);
            double r=g[3+i]-1.,u=r/g[3+i]-eta;
            double alpha=1.+r*(m+u*Y),beta=B-u*L;
            double da=alpha*p.a+beta*p.c-target[i];
            double db=alpha*p.b+beta*p.d-target[3+i];
            d=fmax(d,fmax(fabs(da),fabs(db)));a+=da*da+db*db;
        }
        if(!self&&!(d<=AF_RESIDUAL))return;
        double*o=sol[nsol++];
        o[0]=x;o[1]=y;o[2]=z;o[3]=w;
        o[4]=T;o[5]=gap;o[6]=t;o[7]=V;
    }
    // Stationary cubic for a fixed thickness; polish roots before replay.
    DHD void stationary(double a,double b,double c,double d,double q,double h,const double*g,const double*tgt,bool self){
        if(!(a>1.e-30))return;
        double u=b/(3.*a),v=c/a-3.*u*u,w=d/a+u*(2.*u*u-c/a);
        double disc=.25*w*w+(v/3.)*(v/3.)*(v/3.);
        double root[3];int n=0;
        if(disc<=0.&&v<0.){
            double s=sqrt(-v/3.),ang=acos(fmin(1.,fmax(-1.,-.5*w/(s*s*s))))/3.;
            for(int j=0;j<3;j++)root[n++]=2.*s*cos(ang+2.0943951023931954923*j)-u;
        }else{
            double s=cbrt(-.5*w-copysign(sqrt(fmax(0.,disc)),w));
            root[n++]=s-(s==0.?0.:v/(3.*s))-u;
        }
        for(int i=0;i<n;i++){
            double l=root[i];
            for(int j=0;j<4;j++){
                double residual=fma(fma(fma(a,l,b),l,c),l,d),der=(3.*a*l+2.*b)*l+c;
                if(!(fabs(der)>1.e-25))break;
                l-=residual/der;
            }
            if(fabs(((a*l+b)*l+c)*l+d)>1.e-9*(fabs(a*l*l*l)+fabs(b*l*l)+fabs(c*l)+fabs(d)+1.e-25))continue;
            add(l,l*(q+h*l),g,tgt,self);
        }
    }
    DHD int solve(const DHRef&ref,const double*o,const double*base,const double*g,int kind){
        f=ref.f;low=1.;r.conditioning=0.;nsol=0;
        bool self=true;for(int i=0;i<6;i++)self&=g[i]==base[i];
        double n=g[1],mu=g[4],p0=(base[1]-1.)*o[0]*f,q0=(1.-base[1])*o[1]*f;
        double height0=1.-p0*o[4]/(f*base[1]);
        double phi=p0+height0*q0;
        T=o[4]*n/(f*base[1]);gap=o[5]/f;
        if(!self){
            p0*=AF_BEND;T*=AF_T;gap*=AF_G;
            if(AF_ADAPT!=0.){
                double u=vd6(base),v=vd6(base+3),a=vd6(g),b=vd6(g+3);
                if(!(fabs(a-b)>1.e-10))return 0;
                double ratio=(a/(a-b))/(u/(u-v));
                if(!(ratio>=.18&&ratio<=4.))return 0;
                phi*=1.+AF_ADAPT*(ratio-1.);
            }
            phi*=AF_POWER;
        }
        x=p0/(n-1.);
        y=(p0-phi)/((n-1.)*(1.-T*p0/n));
        if(!(fabs(x)<10.&&fabs(y)<14.&&T*f>=2.&&gap*f>1.e-6))return 0;
        Matrix6 d=front(n);
        B=d.a;eta=(mu-1.)/mu;m=(-d.c-1.)/(mu-1.);
        if(!(fabs(B)>1.e-8))return 0;
        double prop=f*ref.M.a-ref.axis;
        Matrix6 F=ref.F,C=ref.C;F.space(prop);C.space(prop);
        double tgt[6]={F.a,0.,C.a,F.b/f,1.,C.b/f};
#ifdef DR_GC_TABLE
        if(!self){
            const double arr[2][5]=DR_GC_TABLE;
            for(int i=0;i<2;i++){
                tgt[2*i]+=DR_GC*arr[ref.ordinal][i];
                tgt[3+2*i]+=DR_GC*arr[ref.ordinal][i+2];
            }
        }
#endif
        // In each direction the columns are constant offset, L and Y.
        double Z[4][3],H[3][3]={};
        for(int i=0;i<=2;i+=2){
            Matrix6 p=front(g[i]);
            double r=g[3+i]-1.,u=r/g[3+i]-eta,alpha=1.+r*m;
            Z[i][0]=alpha*p.a+B*p.c-tgt[i];Z[i][1]=-u*p.c;Z[i][2]=r*u*p.a;
            Z[i+1][0]=alpha*p.b+B*p.d-tgt[3+i];Z[i+1][1]=-u*p.d;Z[i+1][2]=r*u*p.b;
        }
        double eta2=tan(.026179938779914943),eta3=tan(.052359877559829887);
        double wgt[2]={.5*(6.25/f)*(6.25/f),(eta2*eta2+eta3*eta3)/3.};
        for(int row=0;row<2;row++){
            for(int a=0;a<3;++a)for(int b=0;b<3;++b){
                double P=Z[row][a],Q=Z[2+row][a],p=Z[row][b],q=Z[2+row][b];
                H[a][b]+=wgt[row]*((P-Q)*(p-q)+AF_SECOND*(P+Q)*(p+q)/3.);
            }
        }
        double yy=H[2][2],yl=H[2][1],ll=H[1][1],ye=H[2][0],le=H[1][0];
        double det=fma(yy,ll,-yl*yl);
        r.conditioning=low=det/(yy*ll);
        if(!(det>0.&&r.conditioning>1.e-12))return 0;
        if(!kind){
            double L=(yl*ye-yy*le)/det,Y=(yl*le-ll*ye)/det;
            add(L,Y,g,tgt,self);
        }else{
            double t=o[6]*mu/(f*base[4])*(self?1.:AF_T2);
            double q=(1.-m)/B,h=-1./(B*t);
            stationary(2.*yy*h*h,3.*h*(yl+yy*q),ll+q*(2.*yl+yy*q)+2.*ye*h,le+ye*q,q,h,g,tgt,self);
        }
        return nsol;
    }
    DHD bool recover(int k,const DHRef&b,const double*g,double*S,double&df,double&dp){
        if(k<0||k>=nsol)return false;
        const double*h=sol[k];for(int i=0;i<4;i++){S[i]=h[i]/f;S[i+4]=h[4+i]*f;}
        S[8]=6.25;S[9]=f;
        double L=h[6]*(1.-h[7]*h[3]),Y=L*h[2];
        df=dp=0.;
        for(int i=0;i<3;i++){
            Matrix6 p=front(g[i]);
            double a=g[3+i]-1.,u=a/g[3+i]-eta;
            double alpha=1.+a*(m+u*Y),beta=B-u*L;
            Matrix6 y=train6(S,g[i],g[3+i]);
            if(i==1){df=fabs(1.+f*y.c);A=y.a;}
            y.space(S[7]);
            dp=fmax(dp,fmax(fabs(y.a-alpha*p.a-beta*p.c),fabs(y.b/f-alpha*p.b-beta*p.d)));
        }
        return df<2.e-7&&dp<2.e-7&&isfinite(df+dp+A);
    }
};

