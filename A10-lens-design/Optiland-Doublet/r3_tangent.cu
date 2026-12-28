// Lower bound by a supporting hyperplane of the squared centered ray norm.
// Directional derivatives enclose their entire box. Value at the reference
// is enclosed separately. No uniform Hessian or curvature sign is required.
struct J {
    I c,v,g;
    __device__ J(){}
    __device__ J(double x):c(x),v(x){}
    __device__ J(I x):c(x),v(x){}
    __device__ J(I a,I b,I d):c(a),v(b),g(d){}
};
DX J operator+(J a,J b){return J(a.c+b.c,a.v+b.v,a.g+b.g);}
DX J operator-(J a,J b){return J(a.c-b.c,a.v-b.v,a.g-b.g);}
DX J operator-(J a){return J(-a.c,-a.v,-a.g);}
DX J operator*(J a,J b){return J(a.c*b.c,a.v*b.v,a.v*b.g+a.g*b.v);}
DX J sq(J a){return J(sq(a.c),sq(a.v),I(2.)*a.v*a.g);}
DX J inverse(J a){return J(inverse(a.c),inverse(a.v),-a.g/sq(a.v));}
DX J root(J a){I y=root(a.v);return J(root(a.c),y,a.g/(I(2.)*y));}
DX J operator/(J a,J b){return a*inverse(b);}
DX J param(const double*c,const double*x,const double*B,int t,int j){
    return J(loadI(c+2*t),loadI(x+2*t),I(B[8*t+j]));
}
struct AD{
    J c[4],t[4];
    const double *n,*m;
    DX bool lens(const double *z,const double *x,const double *glass,const int *pair,
                 const double *B,int j){
        n=glass+3*pair[0];m=glass+3*pair[1];
        for(int k=0;k<3;k++){
            c[k]=param(z,x,B,k,j);t[k]=param(z,x,B,k+3,j);
        }
        J f=param(z,x,B,7,j);
        const J u=n[1],w=m[1];
        J a=J(1.)-(u-J(1.))*c[0]*t[0]/u;
        J p=(u-J(1.))*(c[0]-a*c[1]);
        J b=a-t[1]*p;
        J v=-p-(w-J(1.))*c[2]*b;
        J A=b+t[2]*v/w;
        if(!A.v.nz()||!A.c.nz())return false;
        c[3]=(v+inverse(f))/(A*(J(1.)-w));
        t[3]=A*f+param(z,x,B,6,j);
        return c[3].v.valid()&&t[3].v.valid();
    }
    __device__ bool trace(int k,I X0,I Y0,I sa,I ca,J &xout,J &yout){
        J X(X0),Y(Y0),l(0.),u(sa),w(ca);
        for(int j=0;j<4;j++){
            J eta=j==0?inverse(I(n[k])):j==1?I(n[k]):j==2?inverse(I(m[k])):I(m[k]);
            J D=w-c[j]*(X*l+Y*u),rho=sq(X)+sq(Y);
            J c2=sq(D)-sq(c[j])*rho;
            if(!(c2.v.a>0.&&D.v.a>0.&&c2.c.a>0.))return false;
            J inc=root(c2),L=c[j]*rho/(D+inc);
            J x=X+L*l,y=Y+L*u,h=L*w;
            J tr=J(1.)-sq(eta)*(J(1.)-c2);
            if(!(tr.v.a>0.&&tr.c.a>0.))return false;
            J K=root(tr)-eta*inc;
            l=eta*l-K*c[j]*x;
            u=eta*u-K*c[j]*y;
            w=eta*w+K*(J(1.)-c[j]*h);
            if(!(w.v.a>0.&&(J(1.)-c[j]*h).v.a>0.))return false;
            J d=(t[j]-h)/w;
            X=x+l*d;Y=y+u*d;
        }
        xout=X;yout=Y;
        return X.c.valid()&&X.g.valid()&&Y.c.valid()&&Y.g.valid();
    }
};
extern "C" __global__ void tangent(const double*z,const double*x,const double*B,const double *glass,
  const int*pairs,int N,const double *ray,const double *angle,double *out){
    int i=blockIdx.x/24,j=blockIdx.x%3,r=(blockIdx.x%24)/3,t=threadIdx.x;
    if(i>=N)return;
    __shared__ double buf[14][128];
    AD L;
    bool ok=L.lens(z,x,glass,pairs+2*i,B,r);
    I sa=loadI(angle+j*4),ca=loadI(angle+j*4+2);
    double h=0.,dh=0.;
    if(ok){
        J xx,yy;ok=L.trace(1,I(0.),I(0.),sa,ca,xx,yy);
        if(ok){h=.5*(yy.c.a+yy.c.b);dh=.5*(yy.g.a+yy.g.b);}
    }
    I q[7]; // sum of reference x,y, slope x,y, weight, energy, cross
    for(int u=t;u<3072 && ok;u+=128){
        int k=u/1024,b=u%1024;
        const double *node=ray+3*b;
        J X,Y;
        ok=L.trace(k,I(6.25)*I(node[0]),I(6.25)*I(node[1]),sa,ca,X,Y);
        if(!ok)break;
        I w(node[2]);
        I yc=Y.c-I(h),yg=Y.g-I(dh);
        q[0]=q[0]+w*X.c;q[1]=q[1]+w*yc;
        q[2]=q[2]+w*X.g;q[3]=q[3]+w*yg;
        q[4]=q[4]+w;
        q[5]=q[5]+w*(sq(X.c)+sq(yc));
        q[6]=q[6]+w*(X.c*X.g+yc*yg);
    }
    if(!ok)q[4]=I(-1.e6);
    for(int k=0;k<7;k++){buf[2*k][t]=q[k].a;buf[2*k+1][t]=q[k].b;}
    __syncthreads();
    for(int s=64;s>0;s/=2){
        if(t<s)for(int k=0;k<14;k+=2){
            buf[k][t]=__dadd_rd(buf[k][t],buf[k][t+s]);
            buf[k+1][t]=__dadd_ru(buf[k+1][t],buf[k+1][t+s]);
        }
        __syncthreads();
    }
    if(!t){
        for(int k=0;k<7;k++)q[k]=I(buf[2*k][0],buf[2*k+1][0]);
        I e(-1.,1.e10),g(-1.e10,1.e10);
        if(q[4].a>0.){
            e=q[5]-(sq(q[0])+sq(q[1]))/q[4];
            g=I(2.)*(q[6]-(q[0]*q[2]+q[1]*q[3])/q[4]);
        }
        double *o=out+blockIdx.x*4;
        o[0]=e.a;o[1]=e.b;o[2]=g.a;o[3]=g.b;
    }
}
