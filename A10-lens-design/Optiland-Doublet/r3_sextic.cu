// Four jointly prescribed aberrations => a univariate polynomial of
// degree at most six. All lengths here are in d-line focal length units.
// Real roots from derivative bracketing are search proposals, not certificates.
#define HD __device__ __forceinline__
struct V2 { double a,b; };
HD V2 operator+(V2 x,V2 y){return {x.a+y.a,x.b+y.b};}
HD V2 operator-(V2 x,V2 y){return {x.a-y.a,x.b-y.b};}
HD V2 operator*(double a,V2 x){return {a*x.a,a*x.b};}
HD double det(V2 a,V2 b){return a.a*b.b-a.b*b.a;}
HD double absmax(V2 v){return fmax(fabs(v.a),fabs(v.b));}
HD double sqr(double v){return v*v;}
struct Chart6{
    double n,m,q,x,z;
    V2 X,H,O,W,K;
    double s0,s3;
    HD void fixed(double n_,double m_,double q_,double x_,double z_,V2 axial,V2 field){
        n=n_;m=m_;q=q_;x=x_;z=z_;X=axial;H=field;
        double a=x/(1.-n),h=(-m-z)/(m-1.);
        s0=a*x/(n*n);s3=h*(-1.-z/(m*m));
        O={-x/n,s0*a};W={q*(1.+z/m),s3*h};K=X-O;
    }
    HD void variable(double y,V2& L,V2& N,V2& T){
        double d=y-x/(n*n),e=z/(m*m)-y;
        double a=(n*y-x)/(n-1.),b=(m*y-z)/(m-1.);
        L={x/n-y,d*a*a};N={q*(y-z/m),e*b*b};
        T={H.a,H.b-(s0+s3+d*a+e*b)};
    }
    HD void poly(double*c){
        // The four orders below are those of L,N,T as polynomials in y.
        // Incidence and power jumps are affine, the surface energy is cubic.
        double a0=x/(1.-n),a1=n/(n-1.),b0=z/(1.-m),b1=m/(m-1.);
        double d=-x/(n*n),e=z/(m*m);
        double f[4]={d*a0,d*a1+a0,a1,0.};
        double g[4]={e*b0,e*b1-b0,-b1,0.};
        double beta[4],k[4],l[4],u[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            V2 L={j==0?x/n:(j==1?-1.:0.),a0*f[j]+(j?a1*f[j-1]:0.)};
            V2 N={j==0?-q*z/m:(j==1?q:0.),b0*g[j]+(j?b1*g[j-1]:0.)};
            V2 T={j==0?H.a:0.,(j==0?H.b-s0-s3:0.)-f[j]-g[j]};
            V2 U=x*T+L,V=z*T+N;
            if(j==0){U=U-K;V=V+W;}
            beta[j]=det(U,W);
            k[j]=det(K,V);
            l[j]=det(K,L);
            u[j]=det(N,W);
        }
        #pragma unroll
        for(int j=0;j<7;j++)c[j]=0.;
        #pragma unroll
        for(int i=0;i<=3;i++){
            #pragma unroll
            for(int j=0;j<=3;j++){
                c[i+j]+=beta[i]*z*l[j]+u[i]*(x*k[j]+(x+z)*l[j]);
                if(i+j<6)c[i+j+1]+=beta[i]*k[j]-u[i]*l[j];
            }
        }
    }
    // Return a,b,A, c0..3, t,g,u, and the actual two forward target errors.
    HD bool restore(double y,double* result){
        V2 L,N,T;
        variable(y,L,N,T);
        V2 U=y*T+L+N;
        double D=det(K,W),P=det(U,W),Q=det(K,U);
        double E=(D-P)/(x*P-y*D),a=1.+x*E;
        double b=(D-a*det(L,W))/det(N,W);
        double F=b*(D+Q)/((y-z)*D),A=b+z*F;
        double gap=(b-a)/y;
        double b1=E+gap*(1.+y*E)/a;
        double b2=b1+F*(1.+z*b1)/b;
        V2 dx=O+a*L+b*N+A*W-X,dt=E*L+b1*N+b2*W-T;
        double err=fmax(absmax(dx),absmax(dt));
        result[0]=a;result[1]=b;result[2]=A;
        result[3]=x/(1.-n);result[4]=(x-y)/((1.-n)*a);
        result[5]=(y-z)/((m-1.)*b);result[6]=(z+1.)/((1.-m)*A);
        result[7]=n*E;result[8]=gap;result[9]=m*F;
        result[10]=dx.a;result[11]=dx.b;result[12]=dt.a;result[13]=dt.b;
        #pragma unroll
        for(int j=0;j<14;j++)if(!isfinite(result[j]))return false;
        return err<1.e-6;
    }
};

HD double value6(const double*c,int deg,double x){
    double v=c[deg];
    for(int j=deg-1;j>=0;j--)v=v*x+c[j];
    return v;
}
HD double zero6(const double*c,int d,double a,double b,double v,double w){
    double x=(a+b)*.5;
    for(int iter=0;iter<66;iter++){
        double y=c[d],p=0.;
        for(int j=d-1;j>=0;j--){p=p*x+y;y=y*x+c[j];}
        if(y==0.)return x;
        if((y>0.)==(v>0.)){a=x;v=y;}else{b=x;w=y;}
        double z=x-y/p;
        if(z==x)return z;
        if(b-a<2.e-15*(1.+fabs(x)))return fabs(v)<fabs(w)?a:b;
        if(!(z>a&&z<b)||iter%6==5)z=(a+b)*.5;
        x=z;
    }
    return x;
}
// Return all roots whose sign changes on a derivative-monotone piece.
// Exact multiplicities or roots coinciding with an endpoint need an audit.
HD int real6(const double *c,double lo,double hi,double* roots){
    double r[6],h[7],tmp[6];
    int L=6;while(L&&c[L]==0.)L--;
    int count=0;
    for(int d=1;d<=L;d++){
        double f=1.;
        for(int j=0;j<=d;j++){
            h[j]=c[L-d+j]*f;f*=double(L-d+j+1)/double(j+1);
        }
        int next=0;
        double x=lo,v=value6(h,d,lo);
        for(int j=0;j<=count;j++){
            double z=j==count?hi:r[j],w=value6(h,d,z);
            if(v==0.)tmp[next++]=x;
            else if(w!=0.&&((v>0.)!=(w>0.)))tmp[next++]=zero6(h,d,x,z,v,w);
            if(next==d)break;
            x=z;v=w;
        }
        count=next;
        for(int j=0;j<count;j++)r[j]=tmp[j];
    }
    for(int j=0;j<count;j++)roots[j]=r[j];
    return count;
}
extern "C" __global__ void test6(const double*v,int B,double bound,double*coef,int*num,double*out){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=B)return;
    v+=9*i;out+=i*96;
    Chart6 a;
    a.fixed(v[0],v[1],v[2],v[3],v[4],{v[5],v[6]},{v[7],v[8]});
    double c[7],r[6];
    a.poly(c);for(int j=0;j<7;j++)coef[7*i+j]=c[j];
    int n=real6(c,-bound,bound,r);
    num[i]=n;
    for(int j=0;j<n;j++){
        out[16*j]=r[j];
        out[16*j+15]=double(a.restore(r[j],out+16*j+1));
    }
}
