
// The reverse row system written in the FORWARD frame. Lengths are in d-line
// focal lengths. For a fixed first thickness the degree is at most six.
struct DRInterp {
    double u,v,z,k,r;
    __device__ void init(const double*m){
        u=1./(m[0]-m[1]);v=1./(m[2]-m[1]);
        z=m[1]*m[0]*m[2]/(m[2]-m[0]);
        k=1./(m[0]*m[1]);r=m[1]-1.;
    }
    __device__ void fit(const double*b,double&Z,double&P,double&Q)const{
        double a=(b[0]-b[1])*u,c=(b[2]-b[1])*v;
        Q=(a-c)*z;P=fma(-k,Q,a);
        Z=b[1]-(P+Q/(1.+r))*r;
    }
};
struct DRFrame {
    double z,p,q,d,w,h,s0,j0,m,n,r,k,l,omega,T,x;
    __device__ void make(const DRInterp&I,const double*g,const double*alpha,const double*beta,double c,double t){
        n=g[4];m=g[1];r=n-1.;k=r/n;l=(m-1.)/m;
        x=c;T=t;
        double u[3],b[3],v[3];
        for(int i=0;i<3;i++){
            double a=fma((g[i]-1.)*x,beta[i],alpha[i]);
            b[i]=fma(-T/g[i],a,beta[i]);
            v[i]=(g[i]-1.)*b[i];u[i]=a-1.;
        }
        I.fit(b,z,p,q);
        double pv,qv,pu,qu;
        I.fit(v,d,pv,qv);I.fit(u,w,pu,qu);
        // forward y = w/d, reverse third curvature -w/d
        h=fma(pu,d,-pv*w);s0=fma(qu,d,-qv*w);
        omega=alpha[1];j0=b[1];
    }
    __device__ double eval(double*geo=nullptr)const{
        const double a=h,s=s0;
        double B=fma(z,a,-p*d),N=fma(p,s,-q*a),K=fma(z,s,-q*d);
        double H=fma(N,d-a-s,B*s),G=fma(B-N,K,-B*N);
        double J=fma(p,K-N,-q*N/n),H1=fma(k*N,s,H);
        double Ce=(m-1.)*fma(-d,x,w*(1.-T*l*x)),De=fma(-T*l,x,1.);
        double value=fma(-De,H1,fma(-Ce,J,fma(omega,H,G)));
        if(geo){
            // Recover via Z,P,Q,R,S in a second, factored representation.
            double R=a/d,S=s/d,gap=p/R,L=gap*S-q;
            double c2=-S/L,X=R+(z-gap-L)*c2;
            double t=L/(1.-X),V=z-gap-t;
            geo[0]=x;geo[1]=w/d;geo[2]=c2;geo[3]=X/V;
            geo[4]=T;geo[5]=gap;geo[6]=t;geo[7]=V;
        }
        return value;
    }
};
// Coefficients fit from the Lobatto nodes 0,+/−1/2,+/−sqrt(3)/2,+/−1.
// Splitting into even and odd parts reduces to two interpolations of degree 2.
DHD void drQuad(double y0,double y1,double y2,double*p){
    double a=2.*(y1-y0),b=4.*(y2-y1);
    p[4]=(b-a)/.75;p[2]=a-p[4];p[0]=y0-.25*(p[2]+.25*p[4]);
}
DHD double drPoly(const double*p,int n,double x){
    double a=p[n];
    #pragma unroll 1
    for(int i=n-1;i>=0;i--)a=fma(a,x,p[i]);
    return a;
}
// Root isolation by stationary points. Fractions strictly outside the
// finite box and exceptional denominator branches are not classified.
DHD int drRoots(double*p,int degree,double*out){
    double magnitude=0.;
    for(int i=0;i<=degree;i++)magnitude=fmax(magnitude,fabs(p[i]));
    if(!(magnitude>0.&&isfinite(magnitude)))return 0;
    for(int i=0;i<=degree;i++)p[i]/=magnitude;
    while(degree>0&&fabs(p[degree])<1.e-13)degree--;
    if(!degree)return 0;
    double old[9],q[7];int count=0;
    #pragma unroll 1
    for(int n=1;n<=degree;n++){
        int d=degree-n;
        for(int i=0;i<=n;i++){
            double a=p[i+d];
            for(int j=1;j<=d;j++)a*=double(i+j);
            q[i]=a;
        }
        old[0]=-1.;
        for(int i=0;i<count;i++)old[i+1]=out[i];
        old[count+1]=1.;
        int lim=count+1;count=0;
        double l=old[0],a=drPoly(q,n,l);
        #pragma unroll 1
        for(int k=1;k<=lim;k++){
            double h=old[k],b=drPoly(q,n,h);
            if((a<0.&&b>0.)||(a>0.&&b<0.)){
                double lo=l,hi=h;
                #pragma unroll 1
                for(int j=0;j<48;j++){
                    double x=.5*(lo+hi),y=drPoly(q,n,x);
                    if(y==0.){lo=hi=x;break;}
                    if((y>0.)==(a>0.))lo=x;else hi=x;
                }
                if(count<n)out[count++]=.5*(lo+hi);
            }else if(a==0.&&count<n)out[count++]=l;
            if(k==lim&&b==0.&&count<n)out[count++]=h;
            a=b;l=h;
        }
    }
    return count;
}
struct DHGeometry {
    struct {double conditioning;}r;
    int family;
    double alpha[3],beta[3],X,T,mid,span,root[6],low,A;
    DRInterp I;
    __device__ double at(const double*g,double y,double*geo=nullptr)const{
        DRFrame F;double w=fma(span,y,mid);
        F.make(I,g,alpha,beta,family?w:X,family?T:w);
        return F.eval(geo);
    }
    DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int kind){
        family=kind;
        Matrix6 M=b.M;M.space(b.axis);
        double f=b.f;
        alpha[0]=b.F.a;alpha[1]=M.a;alpha[2]=b.C.a;
        beta[0]=b.F.b/f;beta[1]=M.b/f;beta[2]=b.C.b/f;
        bool same=true;
        for(int k=0;k<6;k++)same&=base[k]==g[k];
        I.init(g+3);
        X=o[0]*f*(same?1.:DR_SCALE_X);
        T=o[4]/f*(same?1.:DR_SCALE_T);
        if(!same){
            for(int j=0;j<3;j++)if(j!=1){
                alpha[j]=alpha[1]+DR_ZFAC*(alpha[j]-alpha[1]);
                beta[j]=beta[1]+DR_UFAC*(beta[j]-beta[1]);
            }
#ifdef DR_GC_TABLE
            const double change[2][5]=DR_GC_TABLE;
            const double*delta=change[b.ordinal];
            for(int j=0;j<3;j++){
                const Matrix6 u=j==0?b.F:j==1?b.M:b.C;
                alpha[j]+=DR_GC*((j==1?0.:delta[j/2])+DR_FOCUS*delta[4]*u.c);
                beta[j]+=DR_GC*((j==1?0.:delta[2+j/2])+DR_FOCUS*delta[4]*u.d/f);
            }
#endif
        }
        r.conditioning=1.;
        if(!(isfinite(I.u+I.v+I.z)))return 0;
        mid=family?0.:.5*(2./f+DR_MAXT);
        span=family?DR_MAXX:.5*(DR_MAXT-2./f);
        const double tr[3]={.5,.86602540378443864676,1.};
        double e[3],a[3],p[7];
        p[0]=at(g,0.);
        #pragma unroll 1
        for(int j=0;j<3;j++){
            double u=tr[j],l=at(g,-u),h=at(g,u);
            e[j]=(.5*(h+l)-p[0])/(u*u);
            a[j]=.5*(h-l)/u;
        }
        drQuad(e[0],e[1],e[2],p+2);drQuad(a[0],a[1],a[2],p+1);
        int degree=family?6:4;
        double scale=0.;for(int i=0;i<=degree;i++)scale=fmax(scale,fabs(p[i]));
        double test=fabs(at(g,-.2384)-drPoly(p,degree,-.2384))/fmax(scale,1.e-60);
        r.conditioning=test;low=test;
        if(!(test<1.e-5))return 0;
        double cand[6];int n=drRoots(p,degree,cand);
        int count=0;
        #pragma unroll 1
        for(int j=0;j<n;j++){
            double y=cand[j],s[8];
            // Refine against the direct determinant. Suppress steps outside the box.
            #pragma unroll 1
            for(int i=0;i<3;i++){
                double u=at(g,y),w=1.e-5;
                double m=(at(g,y+w)-at(g,y-w))/(2.*w),v=y-u/m;
                if(!(v>=-1.&&v<=1.&&fabs(v-y)<.002))break;
                y=v;
            }
            at(g,y,s);
            if(!(s[4]*f>=2.-1.e-10&&s[5]*f>1.e-6&&s[6]*f>=2.&&s[7]>0.))continue;
            if(!isfinite(s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]+s[7]))continue;
            root[count++]=y;
        }
        return count;
    }
    DHD bool recover(int j,const DHRef&b,const double*g,double*S,double&df,double&dp){
        at(g,root[j],S);
        const double f=b.f;
        for(int i=0;i<4;i++){S[i]/=f;S[i+4]*=f;}
        S[8]=6.25;S[9]=f;
        df=dp=0.;
        #pragma unroll 1
        for(int i=0;i<3;i++){
            Matrix6 M=train6(S,g[i],g[i+3]);
            if(i==1){df=fabs(1.+M.c*f);A=M.a;}
            M.space(S[7]);
            dp=fmax(dp,fmax(fabs(M.a-alpha[i]),fabs(M.b/f-beta[i])));
        }
        return df<2.e-7&&dp<2.e-7&&isfinite(dp+df+A);
    }
};

