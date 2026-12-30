// Full index-variation forms in a common input basis, physical mm.
// Compiled inside d6branch.py after d6split.background() and screen6sg.
// All real-valued quantities, guard tests and root selection are on device.
#define DHK extern "C" __global__
#define DHD __device__ __noinline__
constexpr int HD_LEDGER=14;

struct Form6B {
    double k,u,w;     // columns (1,0),(0,1) -> K, U, V
    __device__ double det() const { return k*w-u*u; }
    __device__ Form6B shear(double x) const {
        return {k,u+x*k,w+x*(2.*u+x*k)};
    }
    __device__ Form6B local(const Matrix6& L) const {
        // (L^-1)^T * this * L^-1 with det L = 1
        const double a=L.a,b=L.b,c=L.c,d=L.d;
        return {d*(d*k-c*u)-c*(d*u-c*w),
                a*(d*u-c*w)-b*(d*k-c*u),
                a*(a*w-b*u)-b*(a*u-b*k)};
    }
    __device__ double diff(const Form6B& B) const {
        return fmax(100.*fabs(k-B.k),fmax(fabs(u-B.u),.01*fabs(w-B.w)));
    }
    __device__ bool finite() const {
        return isfinite(k)&&isfinite(u)&&isfinite(w);
    }
};
__device__ inline Form6B mix6B(double x,const Form6B& A,double y,const Form6B& B){
    return {x*A.k+y*B.k,x*A.u+y*B.u,x*A.w+y*B.w};
}
__device__ inline Form6B forward6B(const Matrix6& L,const Matrix6& R,double t){
    const double h=R.a-L.a,k=R.b-L.b;
    return {R.a*R.c-L.a*L.c-h*h/t,
            R.b*R.c-L.b*L.c-h*k/t,
            R.b*R.d-L.b*L.d-k*k/t};
}
// Independent primitive: form both index responses from the two physical
// paths, without using the inverse or the congruence used by the generator.
DHD Matrix6 direct6B(const double*S,const double*G,Form6B& A,Form6B& B){
    Matrix6 L={1.,0.,0.,1.},R=L;
    double n=G[1],m=G[4];
    R.glass((n-1.)*S[0],S[4]/n,(1.-n)*S[1]);
    A=forward6B(L,R,S[4]);
    R.space(S[5]);L=R;
    R.glass((m-1.)*S[2],S[6]/m,(1.-m)*S[3]);
    B=forward6B(L,R,S[6]);
    return R;
}
struct Lens6B {
    double left,right,t;
    __device__ bool inverse(const Form6B& H,double det,double n){
        // n material. H must be in the local incident basis.
        // V = 0 is singular (D_abcd=1/n for t>0).
        const double q=H.u-det, e=n-1.+n*n*q;
        if(!(fabs(e)>1.e-11&&fabs(H.w)>1.e-10))return false;
        t=n*n*H.w/e;
        left=(H.u-n*det/(n-1.))/H.w;
        right=q*e/((n-1.)*H.w);
        return t>=2.&&t<5.e4&&fabs(left)<1.&&fabs(right)<1.;
    }
    __device__ void apply(Matrix6& L,double n) const {
        L.glass((n-1.)*left,t/n,(1.-n)*right);
    }
};
struct DHRef {
    Matrix6 M,F,C;
    Form6B t1,t2;
    double axis,f;
    __device__ void make(const double*S,const double*g){
        M=direct6B(S,g,t1,t2);
        f=-1./M.c;axis=S[7];
        F=train6(S,g[0],g[3]);F.space(axis);
        C=train6(S,g[2],g[5]);C.space(axis);
    }
};
static_assert(sizeof(DHRef)<=32*sizeof(double),"reference storage");
__device__ inline double beta6B(const double* G,int k){
    return (G[k]-G[1])/(G[1]-1.);
}
__device__ inline double delta6B(const double* G){
    return (G[0]-G[2])/(G[1]-1.);
}
struct DHGeometry {
    Form6B front,back;
    Lens6B first;
    Matrix6 L;
    double gap[2],A,condition,transfer_error;
    // Three scalar allocations are solved simultaneously. The ordered
    // spectra need not have a particular sign of their Abbe difference.
    DHD bool targets(const DHRef& b,const double* base,const double* g,
                     int family,double shift,double bias){
        const double x=delta6B(g),y=delta6B(g+3),x0=delta6B(base),y0=delta6B(base+3);
        if(!(x>0.&&y>0.))return false;
        const Form6B a=b.t1.shear(shift),c=b.t2.shear(shift);
        const Form6B primary=mix6B(x0,a,y0,c);
        double d=beta6B(g,0),e=beta6B(g+3,0);
        double d0=beta6B(base,0),e0=beta6B(base+3,0);
        if(family){
            // Match F-d and F-C. C-d follows by subtraction.
            double z=d*y-e*x;
            condition=fabs(z)/(fabs(d*y)+fabs(e*x)+1.e-40);
            if(!(condition>2.e-11))return false;
            front=mix6B((d0*y-e*x0)/z,a,(e0*y-e*y0)/z,c);
            back =mix6B((d*x0-d0*x)/z,a,(d*y0-e0*x)/z,c);
        }else if(BRANCH_SPLIT){
            condition=1.;
            front=mix6B(x0/x,a,0.,c);
            back=mix6B(0.,a,y0/y,c);
        }else{
            condition=fabs(x-y)/(fabs(x)+fabs(y)+1.e-40);
            if(!(condition>2.e-11))return false;
            front=mix6B((x0-y)/(x-y),a,(y0-y)/(x-y),c);
            back=mix6B((x-x0)/(x-y),a,(x-y0)/(x-y),c);
        }
        // An optional null direction of the primary form. It also leaves
        // K and U for both colors unchanged. V_Fd is allowed to change.
        front.w+=bias;back.w-=bias*x/y;
        transfer_error=primary.diff(mix6B(x,front,y,back));
        if(family){
            Form6B expected=mix6B(d0,a,e0,c);
            expected.w+=bias*(d-e*x/y);
            transfer_error=fmax(transfer_error,expected.diff(mix6B(d,front,e,back)));
        }
        return front.finite()&&back.finite()&&transfer_error<1.e-9;
    }
    DHD bool rear(double g,double m,Lens6B& lens,double& height) const {
        Matrix6 M=L;M.space(g);
        Form6B loc=back.local(M);
        if(!loc.finite()||!lens.inverse(loc,back.det(),m))return false;
        lens.apply(M,m);
        height=M.a;
        return height>.1&&height<200.;
    }
    DHD int construct(const DHRef& b,const double* base,const double* g,
                      int family,double shift,double bias){
        if(!targets(b,base,g,family,shift,bias))return 0;
        const double n=g[1],m=g[4];
        if(!first.inverse(front,front.det(),n))return 0;
        L={1.,0.,0.,1.};first.apply(L,n);
        // y = h + p*g, l = k + v*g. The tempting cubic in g
        // cancels exactly, leaving alpha*Vloc + det*lambda = 0.
        const double h=L.a,k=L.b,p=L.c,v=L.d;
        const double K=back.k,U=back.u,V=back.w,D=back.det();
        const double alpha=b.M.c-p-m*(v*K-p*U);
        const double c0=alpha*(h*h*V-2.*h*k*U+k*k*K)
                        +D*((m-1.)*h+m*(h*U-k*K));
        const double c1=2.*alpha*(h*p*V-(h*v+p*k)*U+k*v*K)
                        +D*((m-1.)*p+m*(p*U-v*K));
        const double c2=alpha*(p*p*V-2.*p*v*U+v*v*K);
        const double disc=c1*c1-4.*c2*c0;
        if(!(disc>=0.&&isfinite(disc)))return 0;
        const double q=-.5*(c1+copysign(sqrt(disc),c1));
        int found=0;
        for(int i=0;i<2;i++){
            if(i==0?c2==0.:(q==0.||disc==0.))continue;
            double x=(i==0?q/c2:c0/q);
            if(!(x>=1.e-6&&x<5.e4))continue;
            Lens6B B;double h2;
            if(!rear(x,m,B,h2))continue;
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
        if(!rear(gap[i],G[4],B,A))return false;
        S[0]=first.left;S[1]=first.right;S[2]=B.left;S[3]=B.right;
        S[4]=first.t;S[5]=gap[i];S[6]=B.t;
        S[7]=b.axis+(A-b.M.a)*b.f;S[8]=6.25;S[9]=b.f;
        Form6B t1,t2;
        Matrix6 M=direct6B(S,G,t1,t2);
        df=fmax(100.*fabs(M.c-b.M.c),fabs(M.a-A));
        dp=fmax(transfer_error,fmax(front.diff(t1),back.diff(t2)));
        return t1.finite()&&t2.finite()&&isfinite(M.c+M.a+S[7])&&df<1.e-8&&dp<1.e-8;
    }
};
// Independent check: linearize all four ABCD entries with the physical
// lens fixed. Include both off-diagonal forms, for which symmetry follows
// from differentiating det M = 1. Input shear is a change of basis only.
DHD double derivative6B(const double*o,const double*G,const DHRef& b,
                         double dn,double dm,double shift){
    const double step=2.e-4;
    Matrix6 plus=train6(o,G[1]+step*dn,G[4]+step*dm);
    Matrix6 minus=train6(o,G[1]-step*dn,G[4]-step*dm);
    Matrix6 M=b.M;
    plus.b+=shift*plus.a;plus.d+=shift*plus.c;
    minus.b+=shift*minus.a;minus.d+=shift*minus.c;
    M.b+=shift*M.a;M.d+=shift*M.c;
    const double da=(plus.a-minus.a)/(2.*step),db=(plus.b-minus.b)/(2.*step);
    const double dc=(plus.c-minus.c)/(2.*step),dd=(plus.d-minus.d)/(2.*step);
    const Form6B H={M.a*dc-M.c*da,M.a*dd-M.c*db,M.b*dd-M.d*db};
    const Form6B expected=mix6B(dn/(G[1]-1.),b.t1,dm/(G[4]-1.),b.t2).shear(shift);
    if(!H.finite()||!expected.finite())return 1.e90;
    return fmax(H.diff(expected),fabs(M.b*dc-M.d*da-H.u));
}
DHD double restore6B(const double*o,const double*G,const DHRef& b,int mode,
                     int&count,double&condition,double&check){
    DHGeometry h;
    count=h.construct(b,G,G,mode,0.,0.);
    if(!count)return 1.e90;
    condition=fmin(condition,h.condition);
    double nearest=1.e90;
    for(int j=0;j<count;j++){
        double S[10],df,dp,d=0.;
        if(!h.recover(j,b,G,S,df,dp))return 1.e90;
        check=fmax(check,fmax(df,dp));
        for(int k=0;k<=6;k++)d=fmax(d,fabs(S[k]-o[k])/(1.+fabs(o[k])));
        nearest=fmin(nearest,d);
    }
    return nearest;
}
DHK void referenceDH(const double*state,const double*glass,DHRef*chart,double*results,int*bad){
    const int i=blockIdx.x;
    const double *o=state+16*i,*G=glass+6*i;
    DHRef&b=chart[i];b.make(o,G);
    double err=0.,near=0.,sample=0.,check=0.,condition=1.;
    int roots[2]={};
    // The second manufactured lens has positive front power and negative
    // rear power. These examples check algebra only, never compete.
    const double a[]={-.004,.008,.018,-.008,20.,9.,15.,80.};
    const double d[]={.023,-.005,-.008,.010,10.,14.,22.,80.};
    for(int j=0;j<2;j++){
        near=fmax(near,restore6B(o,G,b,j,roots[j],condition,check));
        int r=0;
        const double* test=j?d:a;
        DHRef bh;bh.make(test,G);
        sample=fmax(sample,restore6B(test,G,bh,j,r,condition,check));
        const int w=j?2:0;
        err=fmax(err,derivative6B(o,G,b,G[w]-G[1],G[3+w]-G[4],BRANCH_SHIFT));
        err=fmax(err,derivative6B(o,G,b,j?0.:.01,j?.01:0.,0.));
        DHGeometry check_target;
        if(!check_target.targets(b,G,G,j,BRANCH_SHIFT,BRANCH_BIAS))atomicAdd(bad,1);
        check=fmax(check,check_target.transfer_error);
    }
    if(!(near<5.e-8&&sample<5.e-8&&err<2.e-9&&check<1.e-8))atomicAdd(bad,1);
    double*q=results+i*8;q[0]=roots[0];q[1]=roots[1];q[2]=condition;q[3]=near;
    q[4]=err;q[5]=sample;q[6]=check;q[7]=b.f;
}
