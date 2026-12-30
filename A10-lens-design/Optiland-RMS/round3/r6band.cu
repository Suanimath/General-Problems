// Joint reversal of an adjacent pair with real dispersive prefix/suffix.
extern "C" __global__ void rbSet(const double*base,const double*g,const int*use,I n,I k,I w,int*ids){
    int t=threadIdx.x,j=k+blockIdx.x;
    extern __shared__ double z[];
    for(int i=t;i<n;i+=blockDim.x){
        const double*x=g+3*i,*q=base+24+3*j;
        double a=x[0]-q[0],b=x[1]-q[1],c=x[2]-q[2];
        double h=sqRF(b/.10)+sqRF((a-c)/.0045)+sqRF((.3*a+.7*c-b)/.00024);
        z[i]=use[i]?h:1.e60;
    }
    __syncthreads();
    for(int i=0;i<w;i++){
        double d=1.e50;int u=-1;
        for(int l=t;l<n;l+=blockDim.x)if(z[l]<d){d=z[l];u=l;}
        c6reduce(d,u);
        if(!t&&u>=0){ids[blockIdx.x*w+i]=u;z[u]=1.e60;}
        __syncthreads();
    }
}
D double rbRand(unsigned&seed){seed=rfMix(seed+107u);return (seed+.5)*2.3283064365386963e-10;}
struct RBand {
    O6Window m;
    double u,r;
    int j;
    __device__ __noinline__ void init(const double*s,const double*q,const double*f,int k,double width){
        j=2*k;
        FM p,e,w;
        for(int i=0;i<3;i++){
            p.lens(s,i,0,j-1);if(j)p.space(s[11+j]/FREF);
            m.H[i]={p.a,p.b};m.V[i]={p.c,p.d};
            e.lens(s,i,j+4,11);e.space(q[7]);
            m.suffix[i]={e.a,e.b+(j==8?0.:e.a*s[15+j]/FREF)};
        }
        w.lens(s,1,0,j+3);m.A=w.a;m.C=w.c;
        m.target={q[15]-q[17],q[18]-q[20]};
        m.set(f+24+3*k,f[12+j]/FREF,f[13+j]/FREF,f[14+j]/FREF);
        w.lens(s,1,0,j+1);
        u=w.a;r=w.c;
        double du=fmin(1.27,fmax(.055,2.6*m.t))*width;
        m.lo=fmax(.0125,u-du);m.span=u+du-m.lo;
        m.bot=r-width*3.25;m.height=6.5*width;
    }
};
extern "C" __global__ void rbDraw(const double*s,const double*base,const double*Q,const double*g,
       const int*ids,I w,I k,I off,I total,I changes,I seed,double spread,double width,double penalty,
       int*cnt,double*rank,double*Z,double*rep,double*cal){
    int id=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=total)return;
    int ix=id?(id-1)%(w*w):0,pass=id?(id-1)/(w*w):0;
    int first=ids[ix/w],second=ids[w+(ix%w)],j=2*k;
    const double*q=Q+24*k;
    rank[id]=rank[id+total]=1.e100;
    if(id&&(ix==0||((ix/w!=0)+(ix%w!=0))<changes))return;
    unsigned state=rfMix((id+523u)*(seed+737u));
    double f[60];for(int h=0;h<60;h++)f[h]=s[h];
    for(int h=0;h<3;h++){
        f[24+3*k+h]=g[3*first+h];f[27+3*k+h]=g[3*second+h];
    }
    double h=pass?spread*(.16+.84*rbRand(state)):0.;
    for(int p=0;p<3;p++){
        double ratio=p==1?1.:f[25+3*(k+p/2)]/s[25+3*(k+p/2)];
        double a=f[12+j+p]*ratio;
        if(h>0.){
            double u=rbRand(state);
            if(p==1)a=fmax(.0005,a*exp(h*(u-.5))+.44*h*(rbRand(state)-.34));
            else a=fmax(1.01,a*exp(.40*h*(2.*u-1.)));
        }
        f[12+j+p]=a;
    }
    RBand b;b.init(s,q,f,k,width);
    Q4V uv[12];int visit=0,over=0;
    double err;
    int num=b.m.solve(uv,visit,over,err);
    int a[13]={};a[0]=1;a[1]=visit;a[2]=over;a[3]=num;a[4]=num>1;a[5]=err>=1.e-8;
    double near=1.e60;
    int rays=0,calls=0;
    #pragma unroll 1
    for(int p=-1;p<num;p++){
        int arm=p>=0;
        Q4V x=arm?uv[p]:Q4V{b.u,b.r};
        if(!(x.x>.01&&x.x+x.y*b.m.g>.01))continue;
        double c[4];b.m.geo(x,c);
        double ec=(b.m.direct(c,0)-b.m.direct(c,2)-b.m.target).norm();
        for(int l=0;l<4;l++)f[j+l]=c[l]/FREF;
        FM d;d.lens(f,1,0,j+3);
        double ed=fmax(fabs(d.a-b.m.A),fabs(d.c-b.m.C));
        if(!id){
            if(arm){
                double e=fmax(ed,ec);
                for(int l=0;l<4;l++)e=fmax(e,fabs(f[j+l]-s[j+l]));
                near=fmin(near,e);
            }
            continue;
        }
        if(!(ed<3.e-8&&(!arm||ec<3.e-8)))continue;
        a[6+arm]++;
        double shape=shapeRF(s,f,j);
        if(!(shape>=0.))continue;
        d.lens(f,1,0,5);if(!(d.a>.11))continue;
        f[54]=d.a*FREF/(2.*4.079999998);f[55]=d.a;f[56]=d.b*FREF;
        double t[6];if(!rpImage(f,t,rays,calls))continue;
        a[8+arm]++;
        double score=t[0]+penalty*shape+sqRF(240.*fmax(0.,t[5]-.0201));
        int slot=id+arm*total;
        if(!(score<rank[slot]))continue;
        rank[slot]=score;
        double*r=Z+64*slot;
        for(int l=0;l<64;l++)r[l]=base[l];
        r[42+k]=first;r[43+k]=second;
        for(int l=0;l<6;l++)r[24+3*k+l]=f[24+3*k+l];
        for(int l=j;l<j+4;l++){
            double m=f[25+3*(l/2)];
            r[l]=f[l]*100.*(m-1.)*((l%2)?-1.:1.);
            if(l!=11)r[12+l]=f[12+l]/((l%2)?1.:m);
        }
        r[23]+=t[1]/.05;
        r[48]=.0002;r[49]=0.;r[50]=16.*id+k+1;r[51]=arm;r[56]=r[57]=0.;
        double*dout=rep+16*slot;
        for(int l=0;l<6;l++)dout[l]=t[l];
        dout[6]=shape;dout[7]=ec;dout[8]=ed;dout[9]=x.x;dout[10]=x.y;
        dout[11]=visit;dout[12]=num;dout[13]=p;dout[14]=first;dout[15]=second;
    }
    if(!id){
        cal[0]=near;cal[1]=err;cal[2]=num;cal[3]=visit;cal[4]=over;cal[5]=b.u;cal[6]=b.r;
    }
    a[10]=rays;a[11]=calls;a[12]=rank[id]<1.e50&&rank[id+total]<1.e50;
    if(rank[id]>1.e50)rank[id]=1.e100;
    if(rank[id+total]>1.e50)rank[id+total]=1.e100;
    for(int i=0;i<13;i++)if(a[i])atomicAdd(cnt+i,a[i]);
}
