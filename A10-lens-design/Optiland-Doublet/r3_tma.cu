// The eight signed slope terms are added over fields before taking
// absolute values. Failures contribute no constraint, never a rejection.
DX bool model_ray(const ApertureModel&A,int k,I x,I y,I si,I co,int fused,couplet::V<AM>&image){
    couplet::Path<AM> path;
    if(!path.trace({A.gm[k],A.gm[1]},{A.gm[3+k],A.gm[4]},A.c,A.t,A.f,A.delta,
        {AM(x),AM(y)},AM(si),AM(co),fused,image))return false;
    return image.x.range().valid()&&image.y.range().valid();
}
extern "C" __global__ void radial(const double*chart,const double*glass,int count,
                                const double*radii,int fused,double*lower){
    int z=blockIdx.x*blockDim.x+threadIdx.x,i=z/48,v=z%48;
    if(i>=count)return;
    const double*rad=radii+3*(v/3);
    ApertureModel A;couplet::V<AM> image;
    bool good=A.open(chart,glass+6*i)&&model_ray(A,v%3,loadI(rad),I(0.),I(0.),I(1.),fused,image);
    lower[z]=good?__dmul_rd(rad[2],image.x.range().minsq()):0.;
}
DX void saveA(double*p,const AM&u){
    p[0]=u.c.a;p[1]=u.c.b;
    for(int j=0;j<8;j++){p[2+2*j]=u.g[j].a;p[3+2*j]=u.g[j].b;}
    p[18]=u.err;
}
extern "C" __global__ void expand(const double*x,const double*glass,int n,const double*nodes,
                       const double*angle,int fused,double*out){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    int i=z/9216,k=(z/1024)%3,field=(z/3072)%3,q=z%1024;
    if(i>=n)return;
    ApertureModel A;couplet::V<AM> img;
    bool ok=A.open(x,glass+6*i)&&model_ray(A,k,I(6.25)*I(nodes[3*q]),I(6.25)*I(nodes[3*q+1]),
            loadI(angle+4*field),loadI(angle+4*field+2),fused,img);
    double*p=out+38*z;
    if(!ok){p[0]=p[1]=p[19]=p[20]=0.;p[18]=p[37]=-1.;return;}
    saveA(p,img.x);saveA(p+19,img.y);
}

DX I reduce128(I v,double*lo,double*hi,int t){
    lo[t]=v.a;hi[t]=v.b;
    __syncthreads();
    for(int d=64;d>0;d/=2){
        if(t<d){
            lo[t]=__dadd_rd(lo[t],lo[t+d]);
            hi[t]=__dadd_ru(hi[t],hi[t+d]);
        }
        __syncthreads();
    }
    I a(lo[0],hi[0]);__syncthreads();return a;
}

extern "C" __global__ void support(const double*data,const double*nodes,int n,double*out){
    int t=threadIdx.x,u=blockIdx.x;
    if(u>=6*n)return;
    __shared__ double mem[2][128];
    const double*start=data+((u/2)*3072+t)*38+(u%2)*19;
    I total,mass;
    for(int b=0;b<24;b++){
        const double*o=start+38*128*b;
        if(o[18]<0.)continue;
        I w(nodes[3*((t+128*b)%1024)+2]);
        total=total+w*loadI(o);mass=mass+w;
    }
    total=reduce128(total,mem[0],mem[1],t);
    mass=reduce128(mass,mem[0],mem[1],t);
    I mu=pos(mass)?total/mass:I(0.);
    I sum[10];
    for(int b=0;b<24;b++){
        const double*o=start+38*128*b;
        if(o[18]<0.)continue;
        I w(nodes[3*((t+128*b)%1024)+2]);
        I c=loadI(o)-mu;
        sum[0]=sum[0]+w*sq(c);
        I z=I(2.)*w*c;
        for(int j=1;j<=8;j++)sum[j]=sum[j]+z*loadI(o+2*j);
        sum[9]=sum[9]+I(absmax(z))*I(o[18]);
    }
    double*r=out+u*22;
    for(int j=0;j<10;j++){
        I e=reduce128(sum[j],mem[0],mem[1],t);
        if(!t){r[2*j]=e.a;r[2*j+1]=e.b;}
    }
    if(!t){r[20]=mass.a;r[21]=mass.b;}
}

