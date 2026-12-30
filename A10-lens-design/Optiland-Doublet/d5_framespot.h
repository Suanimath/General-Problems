// Arithmetic U = u + r*d, r in [-1,1], d encloses the divided
// difference on the entire f interval. Keep dependency through all kicks.
DX I sym5(I x){
    const double v=fmax(fabs(x.a),fabs(x.b));
    return I(-v,v);
}
struct Jet5{
    I u,d;
    DX Jet5():u(0.),d(0.){}
    DX Jet5(I p):u(p),d(0.){}
    DX Jet5(I p,I q):u(p),d(q){}
    DX I range()const{return u+sym5(d);}
    DX bool valid()const{return u.valid()&&d.valid();}
};
DX Jet5 operator+(Jet5 a,Jet5 b){return Jet5(a.u+b.u,a.d+b.d);}
DX Jet5 operator-(Jet5 a,Jet5 b){return Jet5(a.u-b.u,a.d-b.d);}
DX Jet5 operator-(Jet5 a){return Jet5(-a.u,-a.d);}
DX Jet5 operator*(I a,Jet5 b){return Jet5(a*b.u,a*b.d);}
DX Jet5 operator*(Jet5 a,I b){return b*a;}
DX Jet5 operator+(Jet5 a,I b){return Jet5(a.u+b,a.d);}
DX Jet5 operator+(I a,Jet5 b){return b+a;}
DX Jet5 operator-(Jet5 a,I b){return Jet5(a.u-b,a.d);}
DX Jet5 operator-(I a,Jet5 b){return Jet5(a-b.u,-b.d);}
DX Jet5 operator/(Jet5 a,I b){return inverse(b)*a;}
DX Jet5 operator*(Jet5 a,Jet5 b){return Jet5(a.u*b.u,a.d*b.u+a.u*b.d+sym5(a.d*b.d));}
DX I jetSqr5(I a){return sq(a);}
DX Jet5 jetSqr5(Jet5 a){return Jet5(sq(a.u),(I(2.)*a.u+sym5(a.d))*a.d);}
DX Jet5 operator/(Jet5 a,Jet5 b){
    I c=a.u/b.u;
    return Jet5(c,(a.d-c*b.d)/b.range());
}
DX Jet5 operator/(I a,Jet5 b){
    I c=a/b.u;
    return Jet5(c,-(c*b.d)/b.range());
}
DX I span5(I a){return a;}
DX I span5(Jet5 a){return a.range();}
DX I jsqrt5(I a){return root(a);}
DX Jet5 jsqrt5(Jet5 a){
    I c=root(a.u);
    return Jet5(c,a.d/(c+root(a.range())));
}
DX Jet5 makejet5(I x){
    double c=midpoint5(x);
    return Jet5(I(c),I(fmax(__dsub_ru(x.b,c),__dsub_ru(c,x.a))));
}
#ifdef __CUDACC__
#define DFRAME __device__ __noinline__
#else
#define DFRAME inline
#endif
// Exact Snell propagation in the entrance frame. alpha is an arbitrary
// guide common to all rays. No optimization of the guide is required.
template<class R> DFRAME bool off5(const Frame5& g,const I sine,const I cosine,int k,
        R iF,I fmin,I alpha,const double* node,I *out){
    const I one(1.);
    R X=I(6.25)*loadI(node)*iF*cosine;
    R Y=I(6.25)*loadI(node+2)*iF*cosine;
    R U=I(0.),V=I(0.);
    R am=I(6.25)*loadI(node)*iF*sine;
    for(int j=0;j<4;j++){
        I n0(j<2?g.F[1]:g.G[1]),N(j<2?g.F[k]:g.G[k]);
        I nd=j&1?n0:one,n=j&1?N:one,m=j&1?one:N;
        I chi=(N-n0)/(n0-one);
        R lx=nd*(g.a[j]*X+g.b[j]*U);
        R ly=nd*(g.a[j]*Y+g.b[j]*(sine+V));
        R px=g.u[j]*X+g.v[j]*U;
        R py=g.u[j]*Y+g.v[j]*(sine+V);
        R jx=px+g.c[j]*lx,jy=py+g.c[j]*ly;
        R pp=jetSqr5(px)+jetSqr5(py),rr=jetSqr5(jx)+jetSqr5(jy)+sq(g.c[j])*jetSqr5(am);
        R iw=sq(n)-rr,ow=sq(m)-rr,ww=sq(n)-pp;
        if(!(span5(iw).a>0.&&span5(ow).a>0.&&span5(ww).a>0.))return false;
        R ga=jsqrt5(iw),gb=jsqrt5(ow),w=jsqrt5(ww);
        R den=sq(n)-(jx*px+jy*py)+w*ga;
        if(!(span5(den).a>0.))return false;
        R sag=g.c[j]*(jetSqr5(lx)+jetSqr5(ly))/den;
        if(!(span5(one-g.c[j]*sag).a>0.))return false;
        R C=nd*(one+chi)*(one+(N+one)/(ga+gb))/((n+ga)*(m+gb));
        R coeff=(chi+pp/(n+w)+C*rr)/w;
        R rx=coeff*lx+(one+coeff)*sag*px;
        R ry=coeff*ly+(one+coeff)*sag*py;
        X=X-g.et[j]*rx;Y=Y-g.et[j]*ry;
        U=U+g.om[j]*rx;V=V+g.om[j]*ry;
    }
    R px=g.D*U-X,py=g.D*(sine+V)-Y;
    R pp=jetSqr5(px)+jetSqr5(py);
    if(!(span5(one-pp).a>0.))return false;
    R w=jsqrt5(one-pp);
    // Subtract the same reference height and tilt (sine,D*sine)
    // from all three colours in this field. Multiplication by fmin
    // instead of f is a lower bound on the centred field energy.
    R r=V+sine*pp/(one+w);
    R sx=g.D*U-X,sy=g.D*r-Y;
    out[0]=span5(fmin*(U+alpha*sx)/w);
    out[1]=span5(fmin*(r+alpha*sy)/w);
    out[2]=span5(fmin*sx/w);
    out[3]=span5(fmin*sy/w);
    for(int j=0;j<4;j++)if(!out[j].valid())return false;
    return true;
}
struct Pupil5{
    Gram5 g;I a,b,W;
    DX void zero(){
        g.empty();a=I(0.);b=I(0.);W=I(0.);
    }
    DX void add(const double* node,const I *point,I cy,I cp){
        I t(node[4]),x=point[0],p=point[2],y=point[1]-cy,q=point[3]-cp;
        if(node[5]>0.)g.add(t,x,p);
        g.add(t,y,q);
        a=a+t*y;b=b+t*q;W=W+t;
    }
    DX void absorb(const Pupil5& v){
        a=a+v.a;b=b+v.b;W=W+v.W;
        g.A=g.A+v.g.A;g.B=g.B+v.g.B;g.C=g.C+v.g.C;
    }
    DX void into(Gram5& res) const{
        if(!W.valid()||W.a<=0.)return;
        I y=g.A-sq(a)/W,c=g.C-sq(b)/W;
        y.a=fmax(0.,y.a);c.a=fmax(0.,c.a);
        I q=g.B-a*b/W;
        if(y.valid()&&q.valid()&&c.valid()){
            res.A=res.A+y;res.B=res.B+q;res.C=res.C+c;
        }
    }
};
DX void addbase5(Gram5& g,const double* prev,I alpha){
    I a=loadI(prev+4),b=loadI(prev+6),c=loadI(prev+8),z=alpha-I(prev[2]);
    g.A=a+I(2.)*z*b+sq(z)*c;g.B=b+z*c;g.C=c;
    g.A.a=fmax(0.,g.A.a);
}
template<class R> DFRAME bool rayset5(Pupil5& arc,const Frame5& lens,const double *ang,const double *pupil,
                  int np,R iF,I fmin,I alpha,int t,int step){
    I sa=loadI(ang),ca=loadI(ang+2);
    I ray[4];double X=0.,Y=0.;
    // Use the first mandatory sample of the same field and d colour for
    // a common constant shift. This is conditioning only.
    if(!off5(lens,sa,ca,1,iF,fmin,alpha,pupil,ray))return false;
    X=midpoint5(ray[1]);Y=midpoint5(ray[3]);
    arc.zero();
    for(int j=t;j<3*np;j+=step){
        const double* node=pupil+6*(j%np);
        if(!off5(lens,sa,ca,j/np,iF,fmin,alpha,node,ray))return false;
        arc.add(node,ray,I(X),I(Y));
    }
    return true;
}
#ifndef __CUDACC__
extern "C" void frame_spot(const double* T,const double* cat,const int* pairs,const double* angles,
                   const double* nodes,int np,int start,int count,int jet,int nfield,
                   const double* par,const double* prev,double limit,int* flags,double* vals){
    for(int j=0;j<count;j++){
        const double* F=cat+3*pairs[2*j],*G=cat+3*pairs[2*j+1],*q=prev+12*j;
        I f=loadI(par+2*j),iF=inverse(f),alpha(q[10]);
        Matrix5 M;M.load(T,F,G);
        Frame5 L;
        flags[j]=95;vals[j]=0.;
        if(!L.make(M,loadI(q),F,G))continue;
        Gram5 g;
        addbase5(g,q,alpha);
        flags[j]=0;
        for(int h=0;h<nfield;h++){
            Pupil5 d;
            const double* a=angles+4*(2-h);
            if(!(jet?rayset5(d,L,a,nodes,np,makejet5(iF),I(f.a),alpha,0,1)
                       :rayset5(d,L,a,nodes,np,iF,I(f.a),alpha,0,1))){flags[j]=96;vals[j]=0.;break;}
            d.into(g);vals[j]=g.lower();
            if(vals[j]>limit){flags[j]=10+h;break;}
        }
    }
}
#else
extern "C" __global__ void frame_spot(const double* T,const double* cat,const int* pairs,const double* angles,
                   const double* nodes,int np,int start,int count,int jet,int nfield,
                   const double* par,const double* prev,double limit,int* flags,double* vals){
    const int j=blockIdx.x,t=threadIdx.x;
    if(j>=count)return;
    const double* F=cat+3*pairs[2*j],*G=cat+3*pairs[2*j+1],*q=prev+12*j;
    I f=loadI(par+2*j),iF=inverse(f),alpha(q[10]);
    Matrix5 M;M.load(T,F,G);
    Frame5 L;
    if(!L.make(M,loadI(q),F,G)){if(!t){flags[j]=95;vals[j]=0.;}return;}
    Gram5 g;
    addbase5(g,q,alpha);
    __shared__ double v[13][128];
    for(int h=0;h<nfield;h++){
        Pupil5 d;d.zero();
        const double *a=angles+4*(2-h);
        bool ok=jet?rayset5(d,L,a,nodes,np,makejet5(iF),I(f.a),alpha,t,blockDim.x)
                   :rayset5(d,L,a,nodes,np,iF,I(f.a),alpha,t,blockDim.x);
        v[0][t]=d.g.A.a;v[1][t]=d.g.A.b;v[2][t]=d.g.B.a;v[3][t]=d.g.B.b;
        v[4][t]=d.g.C.a;v[5][t]=d.g.C.b;v[6][t]=d.a.a;v[7][t]=d.a.b;
        v[8][t]=d.b.a;v[9][t]=d.b.b;v[10][t]=d.W.a;v[11][t]=d.W.b;v[12][t]=ok?1.:0.;
        __syncthreads();
        for(int l=blockDim.x>>1;l;l>>=1){
            if(t<l){
                for(int k=0;k<12;k+=2){
                    v[k][t]=__dadd_rd(v[k][t],v[k][t+l]);
                    v[k+1][t]=__dadd_ru(v[k+1][t],v[k+1][t+l]);
                }
                v[12][t]*=v[12][t+l];
            }
            __syncthreads();
        }
        if(!t){
            if(!v[12][0]){flags[j]=96;vals[j]=0.;}
            else{
                d.g.A=I(v[0][0],v[1][0]);d.g.B=I(v[2][0],v[3][0]);d.g.C=I(v[4][0],v[5][0]);
                d.a=I(v[6][0],v[7][0]);d.b=I(v[8][0],v[9][0]);d.W=I(v[10][0],v[11][0]);
                d.into(g);vals[j]=g.lower();flags[j]=vals[j]>limit?10+h:0;
            }
        }
        __syncthreads();
        if(flags[j]!=0)return;
        __syncthreads();
    }
}
#endif

