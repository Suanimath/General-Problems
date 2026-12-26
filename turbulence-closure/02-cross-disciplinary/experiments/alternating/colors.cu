// G=96 for the outer-line calculation throughout. The 48² tiles (or single
// octagonal pad) have their own strides. Negative frequencies are encoded as
// offset + size. Derivatives are applied before any folding, never after.
constexpr int G0=96;
constexpr int GP=G0*(G0/2+1);
constexpr int NU0=64*(64/2+1);
constexpr int QP=WIDTH*(WIDTH/2+1);
constexpr int QR=WIDTH*WIDTH;
struct Pair { Z x,y; };

__device__ inline Pair contribution(int b,int address,bool band,bool aligned,
        const int *idx,const Z *features,const double *op,const double *obs,
        const Z *w,const Z *phase,const Z *line){
    if(address<0) return {};
    bool reflect=address>=GP;
    int p=reflect?address-GP:address;
    int j=idx[p];
    Z s={};
    if(j>=0){
        s=w[b*NU0+j];
        if(aligned)s=mul(s,conjz(phase[b*NU0+j]));
    }else if(band){
        // The layout includes no slots beyond |k|_inf=32.
        int x=p%(G0/2+1),y=p/(G0/2+1);
        bool left=x==G0/3;
        bool neg=!left && y>G0/2;
        int h=left?y:(neg && x?G0-x:x);
        int f=(b*4+(left?0:2))*G0+h;
        Z a=add(times(line[f],op[2*GP+p]),times(line[f+G0],op[3*GP+p]));
        s=rot(neg?conjz(a):a,obs[b*STRIDE+GAIN]);
        if(!aligned){
            double angle=obs[b*STRIDE+PHI]*x+obs[b*STRIDE+PSI]*(y>G0/2?y-G0:y);
            Z r;
            sincos(angle,&r.y,&r.x);
            s=mul(s,r);
        }
    }
    Pair v={mul(s,features[p]),mul(s,features[GP+p])};
    return reflect?Pair{conjz(v.x),conjz(v.y)}:v;
}

__device__ inline void two_tiles(Z a,Z b,Z c,Z d,int color,Z root,Z diagonal,
        Z *dest,bool corner){
    // The second tile is translated one unit along both axes from the first.
    // The two kx=x-48 terms change sign under the (1,0) translation.
    double sign=color?-1.:1.;
    Z s=add(add(a,b),times(add(c,d),sign));
    Z t=add(add(a,times(b,-1.)),times(add(c,times(d,-1.)),-sign));
    if(color){s=mul(root,s);t=mul(root,t);}
    t=mul(t,diagonal);
    if(corner){s.y=0.;t.y=0.;}
    dest[0]=s;dest[2*QP]=t;
}

extern "C" __global__ void populate(int B,int code,int color,int aligned,
        const int *idx,const Z *features,const double *op,const double *obs,const Z *w,
        const Z *phase,const Z *line,const int *address,const Z *roots,Z *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*QP)return;
    int b=i/QP,p=i%QP;
    Pair u[TILES*TILES];
    #pragma unroll
    for(int j=0;j<TILES*TILES;++j)
        u[j]=contribution(b,address[j*QP+p],oriented(code),aligned,
                          idx,features,op,obs,w,phase,line);
    Z *dest=out+b*2*TILES*QP+p;
    if constexpr(TILES==2){
        bool corner=p%(WIDTH/2+1)%(WIDTH/2)==0 && p/(WIDTH/2+1)%(WIDTH/2)==0;
        Z r=roots[p],s=roots[QP+p];
        two_tiles(u[0].x,u[1].x,u[2].x,u[3].x,color,r,s,dest,corner);
        two_tiles(u[0].y,u[1].y,u[2].y,u[3].y,color,r,s,dest+QP,corner);
    }else{
        Z q=color?conjz(roots[p]):roots[p];
        dest[0]=mul(q,u[0].x);
        dest[QP]=mul(q,u[0].y);
    }
}

__device__ inline Z selected(int j,int b,int i,int color,int aligned,const int *route,
        const Z *coeff,const Z *spectrum,const Z *phase){
    int off=route[j];
    if(off<0)return {};
    bool reflected=off>=QP;
    if(reflected)off-=QP;
    Z a=assemble(0,j,TILES*b,QP,off,spectrum);
    if(reflected)a=conjz(a);
    if constexpr(TILES==2){
        Z q=assemble(0,j,TILES*b+1,QP,off,spectrum);
        if(reflected)q=conjz(q);
        a=add(a,mul(q,conjz(coeff[NU0+j])));
        if(color)a=mul(a,conjz(coeff[j]));
    }else{
        a=mul(a,color?coeff[j]:conjz(coeff[j]));
    }
    a=times(a,1./(TILES*QR));
    return aligned?mul(a,phase[i]):a;
}

// Preserve the first sign for the double evaluations only. Stage-zero
// histories for alternation use this value at startup, not the mean.
extern "C" __global__ void stash(int B,int color,int aligned,const int *route,
            const Z *coeff,const Z *spectrum,const Z *phase,Z *a){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*NU0)return;
    a[i]=selected(i%NU0,i/NU0,i,color,aligned,route,coeff,spectrum,phase);
}
