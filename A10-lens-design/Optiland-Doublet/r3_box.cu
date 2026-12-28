// Directed-rounding elimination for all catalogue pairs in one shape chart.
struct I {
    double a,b;
    __device__ I():a(0.),b(0.){}
    __device__ I(double x):a(x),b(x){}
    __device__ I(double x,double y):a(x),b(y){}
    __device__ bool nz()const{return a>0.||b<0.;}
    __device__ bool valid()const{return isfinite(a)&&isfinite(b)&&a<=b;}
    __device__ double maxsq()const{return fmax(__dmul_ru(a,a),__dmul_ru(b,b));}
    __device__ double minsq()const{return nz()?fmin(__dmul_rd(a,a),__dmul_rd(b,b)):0.;}
};
#define DX __device__ __forceinline__
DX I operator-(I x){return I(-x.b,-x.a);}
DX I operator+(I x,I y){return I(__dadd_rd(x.a,y.a),__dadd_ru(x.b,y.b));}
DX I operator-(I x,I y){return I(__dsub_rd(x.a,y.b),__dsub_ru(x.b,y.a));}
DX I operator*(I u,I v){
   return I(fmin(fmin(__dmul_rd(u.a,v.a),__dmul_rd(u.a,v.b)),fmin(__dmul_rd(u.b,v.a),__dmul_rd(u.b,v.b))),
            fmax(fmax(__dmul_ru(u.a,v.a),__dmul_ru(u.a,v.b)),fmax(__dmul_ru(u.b,v.a),__dmul_ru(u.b,v.b))));
}
DX I inverse(I x){return I(__ddiv_rd(1.,x.b),__ddiv_ru(1.,x.a));}
DX I operator/(I x,I y){return x*inverse(y);}
DX I root(I x){return I(__dsqrt_rd(x.a),__dsqrt_ru(x.b));}
DX I sq(I x){return I(x.minsq(),x.maxsq());}
DX I loadI(const double *p){return I(p[0],p[1]);}
struct Camera{
    I c[4],t[4],f;
    const double *n,*m;
    DX void data(const double *x,const double *glass,const int *pair){
        n=glass+3*pair[0];m=glass+3*pair[1];
        for(int j=0;j<3;j++){
            c[j]=loadI(x+2*j);t[j]=loadI(x+6+2*j);
        }
        f=loadI(x+14);
    }
    DX void para(int k, I &a,I &p,I &b,I &v,I&A){
        const I u=n[k],w=m[k];
        a=I(1.)-(u-I(1.))*c[0]*t[0]/u;
        p=(u-I(1.))*(c[0]-a*c[1]);
        b=a-t[1]*p;
        v=-p-(w-I(1.))*c[2]*b;
        A=b+t[2]*v/w;
    }
    DX bool lens(const double *x,I &p){
        I a,b,v,A;
        para(1,a,p,b,v,A);
        if(!A.nz()||!f.nz())return false;
        c[3]=(v+inverse(f))/(A*(I(1.)-I(m[1])));
        t[3]=A*f+loadI(x+12);
        return c[3].valid()&&t[3].valid();
    }
    DX bool colour(I &diff){
        I value[2];
        for(int k=0;k<3;k+=2){
            I a,p,b,v,A;para(k,a,p,b,v,A);
            I F=-v-(I(m[k])-I(1.))*A*c[3];
            if(!F.nz())return false;
            value[k>>1]=A/F;
        }
        diff=value[0]-value[1];
        return diff.valid();
    }
    DX bool trace(int k,I X,I Y,I sa,I ca,I &xout,I &yout){
        I l(0.),u=sa,w=ca;
        for(int j=0;j<4;j++){
            I eta=j==0?inverse(I(n[k])):j==1?I(n[k]):j==2?inverse(I(m[k])):I(m[k]);
            I B=w-c[j]*(X*l+Y*u),rho=sq(X)+sq(Y);
            I c2=sq(B)-sq(c[j])*rho;
            if(!(c2.a>0.&&B.a>0.))return false;
            I inc=root(c2),L=c[j]*rho/(B+inc);
            I x=X+L*l,y=Y+L*u,h=L*w;
            I tr=I(1.)-sq(eta)*(I(1.)-c2);
            if(!(tr.a>0.))return false;
            I K=root(tr)-eta*inc;
            l=eta*l-K*c[j]*x;
            u=eta*u-K*c[j]*y;
            w=eta*w+K*(I(1.)-c[j]*h);
            if(!(w.a>0.&&(I(1.)-c[j]*h).a>0.))return false;
            I d=(t[j]-h)/w;
            X=x+l*d;Y=y+u*d;
        }
        xout=X;yout=Y;
        return X.valid()&&Y.valid();
    }
};
extern "C" __global__ void axis(const double*x,const double *glass,const int*pairs,int N,
  const double *rad,double threshold,int *codes,double *proof){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    Camera L;
    L.data(x,glass,pairs+2*i);
    I p;
    proof[i]=0.;codes[i]=-1;
    if(!L.lens(x,p))return;
    // Exact Abbe ordering is validated before launch.
    bool rev=i>=N/2;
    if(rev?p.b<=0.:p.a>=0.){codes[i]=1;return;}
    I m=L.m[1];
    I p2=(m-I(1.))*(L.c[2]-L.c[3]+(m-I(1.))*L.t[2]*L.c[2]*L.c[3]/m);
    if(rev?p2.a>=0.:p2.b<=0.){codes[i]=2;return;}
    if(L.t[3].b<60.){codes[i]=3;return;}
    I diff;
    if(!L.colour(diff))return;
    // Binary64 0.1 is slightly larger than the real 1/10.
    if(diff.a>.10||diff.b<-.10){codes[i]=4;return;}
    double s=0.;
    for(int j=0;j<16;j++)for(int k=0;k<3;k++){
        I xx,yy;
        if(!L.trace(k,loadI(rad+j*3),I(0.),I(0.),I(1.),xx,yy))return;
        s=__dadd_rd(s,__dmul_rd(rad[3*j+2],xx.minsq()));
    }
    double value=__ddiv_rd(__dmul_rd(2500.,s),9.);
    codes[i]=value>threshold?5:0;
    proof[i]=value;
}
extern "C" __global__ void field(const double*x,const double *glass,const int*pairs,int N,
  const double *ray,const double *angle,double *out){
    int i=blockIdx.x/3,j=blockIdx.x%3,t=threadIdx.x;
    if(i>=N)return;
    __shared__ double buf[8][128];
    Camera L;I p;
    L.data(x,glass,pairs+2*i);
    bool ok=L.lens(x,p);
    I sa=loadI(angle+j*4),ca=loadI(angle+j*4+2);
    double h=0.;
    if(ok){
        I xx,yy;ok=L.trace(1,I(0.),I(0.),sa,ca,xx,yy);
        if(ok)h=.5*(yy.a+yy.b);
    }
    I ax,ay,W;
    double lo=0.,hi=0.;
    for(int u=t;u<3072 && ok;u+=128){
        int k=u/1024,r=u%1024;
        const double *node=ray+3*r;
        I X,Y,w(node[2]);
        ok=L.trace(k,I(6.25)*I(node[0]),I(6.25)*I(node[1]),sa,ca,X,Y);
        if(!ok)break;
        Y=Y-I(h);
        ax=ax+w*X;ay=ay+w*Y;W=W+w;
        lo=__dadd_rd(lo,__dmul_rd(w.a,__dadd_rd(X.minsq(),Y.minsq())));
        hi=__dadd_ru(hi,__dmul_ru(w.b,__dadd_ru(X.maxsq(),Y.maxsq())));
    }
    buf[0][t]=ax.a;buf[1][t]=ax.b;buf[2][t]=ay.a;buf[3][t]=ay.b;
    buf[4][t]=ok?W.a:-1.e6;buf[5][t]=W.b;buf[6][t]=lo;buf[7][t]=hi;
    __syncthreads();
    for(int s=64;s>0;s/=2){
        if(t<s)for(int k=0;k<8;k+=2){
            buf[k][t]=__dadd_rd(buf[k][t],buf[k][t+s]);
            buf[k+1][t]=__dadd_ru(buf[k+1][t],buf[k+1][t+s]);
        }
        __syncthreads();
    }
    if(!t){
        I r(buf[0][0],buf[1][0]),s(buf[2][0],buf[3][0]),w(buf[4][0],buf[5][0]);
        I e(buf[6][0],buf[7][0]);
        // Subtracting the optimal constant lower-bounds the energy about
        // ANY common centroid, also if the quadrature weight sum is not 3.
        I val=w.a>0.?e-(sq(r)+sq(s))/w:I(-1.,1.e10);
        out[blockIdx.x*2]=val.valid()?fmax(0.,val.a):0.;
        out[blockIdx.x*2+1]=val.valid()?val.b:1.e10;
    }
}
