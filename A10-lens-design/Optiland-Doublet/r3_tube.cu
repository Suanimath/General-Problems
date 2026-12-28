// A Bernstein material family is converted to jets on the current subinterval.
DX QJ segment(const double*p,QJ z){
    I a=loadI(p),b=loadI(p+2);
    return QJ(a)+(b-a)*z;
}
DX QJ segment2(const double*p,QJ z){
    QJ a=segment(p,z),b=segment(p+2,z);
    return a+z*(b-a);
}
DX double maxabs(I u){return fmax(fabs(u.a),fabs(u.b));}
DX bool provepositive(QJ v){
    if(!good(v))return false;
    // Lower envelope a - |b| |z| + e |z|^2 on 0<=|z|<=1.
    double s=maxabs(v.b),k=v.e.a;
    if(k>0.&&s<__dmul_rd(2.,k))
        return __dmul_rd(__dmul_rd(4.,k),v.a.a)>__dmul_ru(s,s);
    return __dadd_rd(__dsub_rd(v.a.a,s),k)>0.;
}
struct Telescope {
    QJ c[4],d[4]; const double*n,*m;
    __device__ bool init(const double*p,const double*glass,const int*pair,I f,I range,I base){
        n=glass+3*pair[0];m=glass+3*pair[1];
        double a=(range.a+range.b)*.5;
        double b=fmax(__dsub_ru(a,range.a),__dsub_ru(range.b,a));
        QJ x(I(a),I(b),I(0.)),r=QJ(I(1.))-x;
        QJ G=segment(p,x),J=segment(p+8,x),E=segment(p+12,x),Z=segment(p+16,x);
        QJ T=segment2(p+20,x),B=segment2(p+26,x),Y=segment2(p+32,x);
        QJ C=T*Y+(T-Y)*B,MY=f*(x*E*Y);
        // Treat possible cemented contacts separately.
        if(!full(G).nz()&&!full(B*T-r*Z*Y).nz())return false;
        if(!divq(C,MY,c[0])||!divq(B*T,MY,c[1]))return false;
        if(!divq(r*Z,f*(x*E),c[2])||!divq(J,f*x,c[3]))return false;
        if(!divq(f*(x*E*Y*Y),T*C,d[0])||!divq(f*(x*G*E),r*T,d[1])||!divq(f*x,r,d[2]))return false;
        d[3]=QJ(base);
        for(int j=0;j<4;j++)if(!good(c[j])||!good(d[j]))return false;
        return true;
    }
    // Axial rays have no skew. -1 proves that a real ray cannot pass.
    // The radial interval contains all 64 azimuthal radii of its ring.
    __device__ int axial(int k,I X,QJ&out,QJ&slope){
        QJ x(X),l,w(I(1.)),one(I(1.));
        for(int j=0;j<4;j++){
            I eta=j==0?inverse(I(n[k])):(j==1?I(n[k]):(j==2?inverse(I(m[k])):I(m[k])));
            // Distance from a sphere's centre to the incident line gives
            // the sine of incidence, with sign.
            QJ sine=l+c[j]*x*w,inc,ct;
            QJ cos2=one-sine*sine;
            if(!sqrtq(cos2,inc))return full(cos2).b<0.?-1:0;
            QJ pass=one-sq(eta)*(sine*sine);
            if(!sqrtq(pass,ct))return full(pass).b<0.?-1:0;
            QJ h,B=w-c[j]*x*l;
            if(!(full(B).a>0.)||!divq(c[j]*x*x,B+inc,h))return 0;
            QJ y=x+h*l,z=h*w;
            QJ K=ct-eta*inc;
            l=eta*l-K*c[j]*y;
            w=eta*w+K*(one-c[j]*z);
            if(!(full(w).a>0.))return full(w).b<0.?-1:0;
            if(!divq(l,w,slope))return 0;
            x=y+slope*(d[j]-z);
        }
        if(!good(x)||!good(slope))return 0;
        out=x;return 1;
    }
    // A necessary test on one off-axis ray. The exact rim samples have
    // tiny nonzero x-components, which are explicitly retained.
    __device__ int rim(int k,I X,I Y,I sa,I ca){
        I u=sa,w=ca,l(0.),prev(0.),rad[4];
        for(int j=0;j<4;j++){
            I cur=full(c[j]),eta=j==0?inverse(I(n[k])):(j==1?I(n[k]):(j==2?inverse(I(m[k])):I(m[k])));
            I B=w-cur*(X*l+Y*u),rho=sq(X)+sq(Y);
            I cos2=sq(B)-sq(cur)*rho;
            if(cos2.b<0.)return 11;
            if(!(cos2.a>0.&&B.a>0.))return 0;
            I inc=root(cos2),L=cur*rho/(B+inc);
            I x=X+L*l,y=Y+L*u,h=w*L;
            rad[j]=sq(x)+sq(y);
            if(!rad[j].valid())return 0;
            if((sq(full(c[j^1]))*rad[j]).a>=1.)return 12;
            I pass=I(1.)-sq(eta)*(I(1.)-cos2);
            if(pass.b<0.)return 13;
            if(!(pass.a>0.))return 0;
            I K=root(pass)-eta*inc;
            l=eta*l-K*cur*x;u=eta*u-K*cur*y;
            w=eta*w+K*(I(1.)-cur*h);
            if(w.b<0.)return 14;
            if(!(w.a>0.))return 0;
            I step=(full(d[j])-h)/w;
            X=x+l*step;Y=y+u*step;
        }
        return 0;
    }
};
extern "C" __global__ void axialcheck(const double*coef,const int*pairs,const int*ab,const double*gl,
        const double*f,const int*pick,const double*x,int N,const double*rad,const double*rim,
        const double*an,const double*rootplane,double threshold,int*flags){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    int i=pick[j];
    const int*pair=pairs+2*i;
    const double*p=coef+38*i;
    I w=loadI(x+2*j);
    Algebra q;
    q.eval(p,w);
    int code=q.physical(I(gl[3*pair[0]+1]),I(gl[3*pair[1]+1]),loadI(f),ab[pair[0]]>ab[pair[1]],1);
    flags[j]=code;
    if(code)return;
    Telescope D;
    if(!D.init(p,gl,pair,loadI(f),w,loadI(rootplane)))return;
    for(int k=0;k<2;k++){
        int z=D.rim(0,I(6.25)*I(rim[2*k]),I(6.25)*I(rim[2*k+1]),loadI(an+8),loadI(an+10));
        if(z){flags[j]=z;return;}
    }
    QJ A,B,C;
    I limit=I(9.)*I(threshold)/I(2500.);
    for(int s=0;s<48;s++){
        int h=s%16,k=s/16;
        int r=(h*5+11)%16;
        QJ X,L;
        int u=D.axial(k,loadI(rad+3*r),X,L);
        if(u<0){flags[j]=15;return;}
        if(!u)continue;
        I wt(rad[3*r+2]);
        A=A+wt*(X*X);B=B+wt*(X*L);C=C+wt*(L*L);
        if(s==2||s==7||s==15||s==47){
            if(full(C).a>0.&&provepositive((A-QJ(limit))*C-B*B)){flags[j]=16;return;}
        }
    }
}
