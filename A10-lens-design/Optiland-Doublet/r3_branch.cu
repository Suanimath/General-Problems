// Enclose x=x0+r*s with |s|<=1. All radii/lengths derived as rational
// functions of x; QJ is defined in r3_focal.cu with the domain [-1,1].
struct Fibre {
    QJ c[4],d[4];
    const double*G;
    __device__ QJ poly(const double *p,QJ x) {
        QJ v(loadI(p+14));
        for(int i=6;i>=0;i--)v=v*x+QJ(loadI(p+2*i));
        return v;
    }
    __device__ bool setup(const double*p,const double*glass,const double*dom){
        G=glass;
        double m=(dom[0]+dom[1])*.5;
        double w=fmax(__dsub_ru(m,dom[0]),__dsub_ru(dom[1],m));
        QJ x(I(m),I(w),I(0.));
        for(int i=0;i<8;i++){
            QJ y;
            if(!divq(poly(p+32*i,x),poly(p+32*i+16,x),y)||!good(y))return false;
            if(i<4)c[i]=y;else d[i-4]=y;
        }
        return true;
    }
    __device__ bool ray(int k,I px,I py,I sa,I ca,QJ*out){
        QJ X(px),Y(py),l,v(sa),w(ca),one(I(1.));
        for(int j=0;j<4;j++){
            I eta=j==0?inverse(I(G[k])):(j==1?I(G[k]):(j==2?inverse(I(G[3+k])):I(G[3+k])));
            QJ B=w-c[j]*(X*l+Y*v),rho=X*X+Y*Y;
            QJ mu=B*B-c[j]*c[j]*rho,inc,L,ct;
            if(!(full(B).a>0.)||!sqrtq(mu,inc)||!divq(c[j]*rho,B+inc,L))return false;
            QJ x=X+l*L,y=Y+v*L,h=w*L;
            if(!sqrtq(one-sq(eta)*(one-mu),ct))return false;
            QJ K=ct-eta*inc;
            QJ u=K*c[j];
            l=eta*l-u*x;v=eta*v-u*y;
            QJ z=one-c[j]*h;
            w=eta*w+K*z;
            QJ step;
            if(!(full(z).a>0.&&full(w).a>0.)||!divq(d[j]-h,w,step))return false;
            X=x+l*step;Y=y+v*step;
        }
        out[0]=X;out[1]=Y;
        return divq(l,w,out[2])&&divq(v,w,out[3])&&good(X)&&good(Y)&&good(out[2])&&good(out[3]);
    }
};
extern "C" __global__ void fields(const double*coeff,const double*glass,const double*range,
                    int N,const double*nodes,const double*angles,double*out){
    int i=blockIdx.x/3,j=blockIdx.x%3,t=threadIdx.x;
    if(i>=N)return;
    Fibre D;
    bool ok=D.setup(coeff,glass,range+2*i);
    I sa=loadI(angles+4*j),ca=loadI(angles+4*j+2);
    QJ base[4],sum[7];
    if(!ok||!D.ray(1,I(0.),I(0.),sa,ca,base))for(int l=0;l<4;l++)base[l]=QJ(I(0.));
    I weights;
    for(int u=t;u<3072&&ok;u+=blockDim.x){
        int k=u/1024,r=u%1024;
        const double *node=nodes+3*r;
        QJ ray[4];
        // Restriction to the subset with non-singular tracing only relaxes
        // a minimum about a common field centroid. Weights are never enlarged.
        if(!D.ray(k,I(6.25)*I(node[0]),I(6.25)*I(node[1]),sa,ca,ray))continue;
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
    // Reuse the reduction of the three centred moments from r3_focal.cu.
    // BEGIN_SHARED_REDUCTION
