// q=100/f - 1. Each jet encloses a+b*q+e(q)*q^2 over 99<=f<=101.
struct QJ {
    I a,b,e;
    __device__ QJ(){}
    __device__ QJ(I x):a(x){}
    __device__ QJ(I x,I y,I z):a(x),b(y),e(z){}
};
DX I par(){return I(__ddiv_rd(-1.,101.),__ddiv_ru(1.,99.));}
DX I full(QJ x){return x.a+par()*(x.b+par()*x.e);}
DX QJ operator+(QJ x,QJ y){return QJ(x.a+y.a,x.b+y.b,x.e+y.e);}
DX QJ operator-(QJ x,QJ y){return QJ(x.a-y.a,x.b-y.b,x.e-y.e);}
DX QJ operator*(I u,QJ y){return QJ(u*y.a,u*y.b,u*y.e);}
DX QJ operator*(QJ x,QJ y){
    return QJ(x.a*y.a,x.a*y.b+x.b*y.a,x.a*y.e+y.a*x.e+(x.b+par()*x.e)*(y.b+par()*y.e));
}
DX bool divq(QJ x,QJ y,QJ &z){
    I den=full(y);
    if(!den.nz()||!y.a.nz())return false;
    I a=x.a/y.a,b=(x.b-y.b*a)/y.a;
    z=QJ(a,b,(x.e-y.e*(a+par()*b)-y.b*b)/den);
    return true;
}
DX bool sqrtq(QJ x,QJ &y){
    I v=full(x);
    if(!(v.a>0.&&x.a.a>0.))return false;
    I a=root(x.a),b=x.b/(I(2.)*a),den=root(v)+a+par()*b;
    if(!(den.a>0.))return false;
    y=QJ(a,b,(x.e-sq(b))/den);return true;
}
DX bool good(QJ x){return x.a.valid()&&x.b.valid()&&x.e.valid();}
struct FinalCap{
    Camera L;
    QJ last;
    I dist;
    DX bool setup(const double*x,const double *glass,const int*pair,I &p){
        L.data(x,glass,pair);
        I a,b,v,A;
        L.para(1,a,p,b,v,A);
        if(!A.nz())return false;
        I den=A*(I(1.)-I(L.m[1]));
        I scale=I(1.)/I(100.);
        last=QJ((v+scale)/den,scale/den,I(0.));
        L.c[3]=full(last);
        dist=I(100.)*A;
        return good(last)&&dist.valid();
    }
    __device__ bool ray(int k,I X,I Y,I sa,I ca,QJ*out){
        I l(0.),u=sa,w=ca;
        for(int j=0;j<3;j++){
            I eta=j==0?inverse(I(L.n[k])):j==1?I(L.n[k]):inverse(I(L.m[k]));
            I c=L.c[j],B=w-c*(X*l+Y*u),rho=sq(X)+sq(Y);
            I c2=sq(B)-sq(c)*rho;
            if(!(c2.a>0.&&B.a>0.))return false;
            I inc=root(c2),d=c*rho/(B+inc);
            I x=X+l*d,y=Y+u*d,h=w*d;
            I tr=I(1.)-sq(eta)*(I(1.)-c2);
            if(!(tr.a>0.))return false;
            I K=root(tr)-eta*inc;
            l=eta*l-K*c*x;u=eta*u-K*c*y;w=eta*w+K*(I(1.)-c*h);
            if(!(w.a>0.&&(I(1.)-c*h).a>0.))return false;
            I e=(L.t[j]-h)/w;
            X=x+l*e;Y=y+u*e;
        }
        I eta(L.m[k]),rho=sq(X)+sq(Y);
        QJ B=QJ(w)-(X*l+Y*u)*last;
        QJ c2=B*B-rho*(last*last),inc,d;
        if(!(full(B).a>0.)||!sqrtq(c2,inc)||!divq(rho*last,B+inc,d))return false;
        QJ x=QJ(X)+l*d,y=QJ(Y)+u*d,h=w*d;
        QJ one(I(1.)),ct;
        if(!sqrtq(one-sq(eta)*(one-c2),ct))return false;
        QJ K=ct-eta*inc;
        QJ z=one-last*h;
        QJ W=QJ(eta*w)+K*z;
        if(!(full(z).a>0.&&full(W).a>0.))return false;
        if(!divq(QJ(eta*l)-K*last*x,W,out[2])||!divq(QJ(eta*u)-K*last*y,W,out[3]))return false;
        QJ r(I(1.),I(1.),I(0.)),b=QJ(dist)-r*h;
        out[0]=r*x+b*out[2];out[1]=r*y+b*out[3];
        return good(out[0])&&good(out[1])&&good(out[2])&&good(out[3]);
    }
};
DX void writejet(double *out,QJ v){
    out[0]=v.a.a;out[1]=v.a.b;out[2]=v.b.a;out[3]=v.b.b;out[4]=v.e.a;out[5]=v.e.b;
}
extern "C" __global__ void necessary(const double*x,const double *glass,const int*pairs,int N,int *codes){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    FinalCap D;I p;
    codes[i]=-1;
    if(!D.setup(x,glass,pairs+2*i,p))return;
    Camera &L=D.L;
    bool rev=i>=N/2;
    if(rev?p.b<=0.:p.a>=0.){codes[i]=1;return;}
    I m=L.m[1];
    I p2=(m-I(1.))*(L.c[2]-L.c[3]+(m-I(1.))*L.t[2]*L.c[2]*L.c[3]/m);
    if(rev?p2.a>=0.:p2.b<=0.){codes[i]=2;return;}
    I a,b,v,A,V,H;
    L.para(0,a,p,b,v,A);L.para(2,a,p,b,V,H);
    I FF=-v-(I(L.m[0])-I(1.))*A*L.c[3];
    I FC=-V-(I(L.m[2])-I(1.))*H*L.c[3];
    I num=H*v-A*V+A*H*(I(L.m[0])-I(L.m[2]))*L.c[3];
    I den=FF*FC;
    codes[i]=num.minsq()>(I(.10)*den).maxsq()?3:0;
}
extern "C" __global__ void axial_poly(const double*x,const double *glass,const int*pairs,int N,
                                      const double *rad,double*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    FinalCap D;I p;
    double *dst=out+18*i;
    for(int j=0;j<18;j++)dst[j]=0.;
    if(!D.setup(x,glass,pairs+2*i,p))return;
    QJ A,B,C;
    for(int j=0;j<16;j++)for(int k=0;k<3;k++){
        QJ ray[4];
        if(!D.ray(k,loadI(rad+j*3),I(0.),I(0.),I(1.),ray))return;
        I weight(rad[3*j+2]);
        A=A+weight*(ray[0]*ray[0]);
        B=B+weight*(ray[0]*ray[2]);
        C=C+weight*(ray[2]*ray[2]);
    }
    if(!good(A)||!good(B)||!good(C))return;
    writejet(dst,A);writejet(dst+6,B);writejet(dst+12,C);
}
extern "C" __global__ void full_poly(const double*x,const double *glass,const int*pairs,int N,
    const double*nodes,const double*angles,double *out){
    int i=blockIdx.x/3,j=blockIdx.x%3,t=threadIdx.x;
    if(i>=N)return;
    FinalCap D;I p;
    bool ok=D.setup(x,glass,pairs+2*i,p);
    I sa=loadI(angles+j*4),ca=loadI(angles+j*4+2);
    QJ base[4],sum[7];
    if(ok)ok=D.ray(1,I(0.),I(0.),sa,ca,base);
    I weights;
    for(int u=t;u<3072&&ok;u+=blockDim.x){
        int k=u/1024,r=u%1024;
        const double* node=nodes+3*r;
        QJ ray[4];
        ok=D.ray(k,I(6.25)*I(node[0]),I(6.25)*I(node[1]),sa,ca,ray);
        if(!ok)break;
        I w(node[2]);
        for(int a=0;a<4;a++){
            ray[a]=ray[a]-base[a];
            sum[a]=sum[a]+w*ray[a];
        }
        weights=weights+w;
        sum[4]=sum[4]+w*(ray[0]*ray[0]+ray[1]*ray[1]);
        sum[5]=sum[5]+w*(ray[0]*ray[2]+ray[1]*ray[3]);
        sum[6]=sum[6]+w*(ray[2]*ray[2]+ray[3]*ray[3]);
    }
    __shared__ double buf[44][64];
    if(!ok)weights=I(-1.e5);
    buf[42][t]=weights.a;buf[43][t]=weights.b;
    for(int a=0;a<7;a++){
        int h=6*a;
        buf[h][t]=sum[a].a.a;buf[h+1][t]=sum[a].a.b;
        buf[h+2][t]=sum[a].b.a;buf[h+3][t]=sum[a].b.b;
        buf[h+4][t]=sum[a].e.a;buf[h+5][t]=sum[a].e.b;
    }
    __syncthreads();
    for(int r=32;r>0;r/=2){
        if(t<r)for(int a=0;a<44;a+=2){
            buf[a][t]=__dadd_rd(buf[a][t],buf[a][t+r]);
            buf[a+1][t]=__dadd_ru(buf[a+1][t],buf[a+1][t+r]);
        }
        __syncthreads();
    }
    if(t==0){
        double *dst=out+18*blockIdx.x;
        for(int a=0;a<18;a++)dst[a]=0.;
        I W(buf[42][0],buf[43][0]);
        if(!(W.a>0.))return;
        for(int a=0;a<7;a++){
            int h=6*a;
            sum[a]=QJ(I(buf[h][0],buf[h+1][0]),I(buf[h+2][0],buf[h+3][0]),I(buf[h+4][0],buf[h+5][0]));
        }
        I m=inverse(W);
        QJ A=sum[4]-m*(sum[0]*sum[0]+sum[1]*sum[1]);
        QJ B=sum[5]-m*(sum[0]*sum[2]+sum[1]*sum[3]);
        QJ C=sum[6]-m*(sum[2]*sum[2]+sum[3]*sum[3]);
        if(!good(A)||!good(B)||!good(C))return;
        writejet(dst,A);writejet(dst+6,B);writejet(dst+12,C);
    }
}
