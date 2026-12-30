// Independent v2.1 wide-angle audit. All optical quantities are IEEE binary64.
// The CUDA translation unit is self contained for NVRTC.
#define D __device__ __forceinline__
constexpr int M=17, W=128;
constexpr double PI=3.14159265358979323846264338327950288;
constexpr double BIG=1.e90;
struct Row { double R,t,r,z,glass,n[3],al[3],conic,x,y,rx,ry,rz,rmin; };
struct Input { double count,stop,diam,zi; Row f[M]; };
struct Config {
    int m,s; double radius,ef,xp,a0,b0,epd,ttl,fn,bfd;
    double c[M],t[M],rad[M],n[M][3],al[M][3],nodes[48];
};
struct Stats {
    double height[M],walk,cap,aim,angle,trans,forward,absorb,steps,invalid,total;
};
struct Probe { double x,y,i,j,op,amp; };
struct Ref { Probe center; double width[2],sign[2],R; };
struct Data { Config l; Stats stats; Ref ref[12]; double mech[64],dist[4]; int bad; };
static_assert(sizeof(Data)<8192 && sizeof(Input)<4096,"Storage size");
D double sq(double x) {return x*x;}
D double wl(int w) {return w==0?.0004861327:w==1?.0005875618:.0006562725;}
D double sag(double c,double h) {return c*h*h/(1.+sqrt(1.-sq(c*h)));}
D void maxD(double* p,double x){
  unsigned long long* u=(unsigned long long*)p;
  unsigned long long a=*u;
  while (__longlong_as_double(a)<x) {
    unsigned long long b=atomicCAS(u,a,__double_as_longlong(x));
    if(b==a) break;
    a=b;
  }
}
D void minD(double* p,double x){
  unsigned long long* u=(unsigned long long*)p;
  unsigned long long a=*u;
  while (__longlong_as_double(a)>x) {
    unsigned long long b=atomicCAS(u,a,__double_as_longlong(x));
    if(b==a) break;
    a=b;
  }
}
D double gl(int i,int k) {
    double x=cos(PI*(i+.75)/(k+.5));
    for(int it=0;it<12;it++){
        double a=1.,b=x;
        for(int j=2;j<=k;j++){ double c=((2*j-1)*x*b-(j-1)*a)/j; a=b; b=c; }
        double d=b*(x*x-1.)/(k*(x*b-a));
        x-=d;
        if(fabs(d)<1e-16) break;
    }
    return sqrt((1+x)*.5);
}
extern "C" __global__ void init(const Input* p,Data* d){
    int h=threadIdx.x;
    Config &l=d->l;
    if(h<48) l.nodes[h]=h<16?gl(h,16):gl(h-16,32);
    if(h) return;
    l.m=(int)p->count; l.s=(int)p->stop; l.radius=.5*p->diam;
    bool ok=isfinite(l.radius)&&l.radius>0.;
    double a=1,b=0,c=0,e=1,g=1,x=0,u=1,z=0;
    for(int i=0;i<l.m;i++){
        const Row& f=p->f[i];
        double k=1./f.R;
        ok=ok && isfinite(k) && isfinite(f.t) && f.t>=0 && isfinite(f.r) && f.r>0 &&
           fabs(z-f.z)<1.e-9 && f.conic==0 && f.x==0 && f.y==0 && f.rx==0 && f.ry==0 && f.rz==0 && f.rmin==0;
        for(int w=0;w<3;w++){
            ok=ok && isfinite(f.n[w]) && isfinite(f.al[w]) && f.n[w]>0 && f.al[w]>=0;
            ok=ok && (f.glass || (f.n[w]==1 && f.al[w]==0));
            l.n[i][w]=f.n[w]; l.al[i][w]=f.al[w];
        }
        l.c[i]=k; l.t[i]=f.t; l.rad[i]=f.r;
        double n=f.n[1],power=k*(n-g);
        c-=power*a; e-=power*b;
        if(i==l.s) {l.a0=a; l.b0=b;}
        if(i>=l.s) {u-=power*x;x+=u*f.t/n;}
        a+=c*f.t/n; b+=e*f.t/n;
        z+=f.t;g=n;
    }
    l.ef=-1./c; l.xp=-x/u; l.ttl=z; l.bfd=l.t[l.m-1];
    l.epd=p->diam/fabs(l.a0); l.fn=l.ef/l.epd;
    ok=ok && isfinite(l.ef)&&isfinite(l.epd)&&isfinite(l.xp)&&isfinite(l.fn)&&
        fabs(z-p->zi)<1.e-9 && l.rad[l.s]+1.e-9>=l.radius;
    d->bad=!ok;
    Stats &s=d->stats;
    s.walk=s.angle=s.trans=s.forward=s.absorb=BIG;
    s.cap=s.aim=s.steps=s.invalid=s.total=0;
    for(int i=0;i<M;i++)s.height[i]=0;
}
extern "C" __global__ void mechanical(const Input* p,Data* d){
    if(threadIdx.x) return;
    Config& l=d->l;
    double mr[M],*r=d->mech;
    bool ok=!d->bad;
    int num=0,first=-1,last=-1;
    for(int i=0;i<l.m;i++) {
        mr[i]=l.rad[i];
        bool before=i>0 && p->f[i-1].glass;
        if (p->f[i].glass) {
            num++;
            ok=ok && p->f[i].n[0]!=p->f[i].n[2];
            if(first<0) first=i;
            last=i+1;
        } else if(!before) ok=ok && i==l.s && l.c[i]==0;
    }
    ok=ok && num>=5 && num<=8 && last<l.m && first>=0 &&
        p->f[l.s].z>=p->f[first].z-1.e-9 && p->f[l.s].z<=p->f[last].z+1.e-9;
    if(first>=0 && last<l.m) {
        l.ttl=p->zi-p->f[first].z;
        l.bfd=p->zi-p->f[last].z;
    }
    for(int i=0;i+1<l.m;){
        if(!p->f[i].glass){i++;continue;}
        double h=l.rad[i]; int j=i;
        while(j+1<l.m && p->f[j].glass) h=fmax(h,l.rad[++j]);
        for(int k=i;k<=j;k++) mr[k]=h;
        i=j;
    }
    double edge=BIG,thick=BIG,cap=BIG,pair=BIG,front=-1,back=-1,lim=-1,caplim=-1;
    for(int i=0;i<l.m;i++) {
        if(l.c[i]!=0) {
            double v=1./fabs(l.c[i])-mr[i];
            if(v<cap){cap=v;caplim=i;}
            ok=ok && v>0;
        }
        for(int j=i+1;j<l.m;j++) {
            double h=fmin(mr[i],mr[j]),t=p->f[j].z-p->f[i].z;
            double g=t+sag(l.c[j],h)-sag(l.c[i],h);
            ok=ok && isfinite(g) && fmin(g,t)>=-1.e-9;
            if(fmin(g,t)<pair){pair=fmin(g,t);front=i;back=j;}
            if(j==i+1 && p->f[i].glass) {
                if(g<edge){edge=g;lim=i;}
                thick=fmin(thick,t);
            }
            if(j==i+1 && t==0 && l.c[j]==l.c[i] && l.c[i]!=0) ok=false;
        }
        r[20+i]=mr[i];
    }
    r[19]=l.t[l.m-1]-sag(l.c[l.m-1],mr[l.m-1]);
    ok=ok && r[19]>=-1.e-9 && edge>=1.-1.e-9 && thick>=2.-1.e-9 && l.ef>=23.52 && l.ef<=24.48 &&
       l.fn>=3.8 && l.fn<=4.2 && l.ttl<=80. && l.bfd>=12.;
    r[0]=ok; r[1]=l.ef; r[2]=l.fn; r[3]=l.epd; r[4]=l.xp; r[5]=l.bfd; r[6]=l.ttl;
    r[7]=num;r[8]=thick;r[9]=edge;r[10]=lim;r[11]=pair;r[12]=front;r[13]=back;
    r[14]=cap;r[15]=caplim;r[16]=d->bad;r[17]=l.radius;r[18]=l.s;
}
struct V {
    double x,y,z;
    D V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    D V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    D V operator*(double s) const {return {s*x,s*y,s*z};}
    D double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
};
D void tangent(V& p,V& v,double L,V inc,V normal,double ci,double eta,double k,double c,V out,double ct){
    p=p+v*L;
    p=p-inc*(p.dot(normal)/ci);
    v=v*eta-p*(k*c);
    v=v-normal*(v.dot(out)/ct);
}
D void reset(Stats &s) {
    s.walk=s.angle=s.trans=s.forward=s.absorb=BIG;
    s.aim=s.cap=s.steps=s.invalid=s.total=0.;
    #pragma unroll
    for(int i=0;i<M;i++)s.height[i]=0.;
}
extern "C" __global__ void frames(Data *d,const double* f) {
    if(threadIdx.x)return;
    bool ok=isinf(f[0]) && f[0]>0. && f[1]==1. && f[2]==0.;
    for(int i=3;i<8;i++)ok=ok && f[i]==0.;
    if(!ok){d->bad=1;d->mech[0]=0;d->mech[16]=1;}
}
D bool shoot(const Config& l,int w,double th,double u,double v,Probe& r,Stats& s) {
    const double sn=sin(th),cs=cos(th),x=l.radius*u,y=l.radius*v;
    double X=x/l.a0,Y=(y-l.b0*sn/cs)/l.a0;
    for(int j=0;j<50;j++){
        V p{X,Y,0},d{0,sn,cs},px{1,0,0},py{0,1,0},dx{0,0,0},dy{0,0,0};
        double n=1,abs=0,op=sn*Y,tau=0;
        bool again=false;
        s.cap=0;s.walk=s.angle=s.trans=s.forward=BIG;
        for(int i=0;i<l.m;i++){
            double c=l.c[i],q=l.n[i][w],a=p.z-.5*c*p.dot(p),b=d.z-c*p.dot(d);
            double norm=sqrt(b*b+2*c*a);
            if(!(norm>0.)) return false;
            double L=b>0?-2.*a/(b+norm):(b-norm)/c;
            p=p+d*L;
            op+=n*L; tau+=abs*L;
            V N{-c*p.x,-c*p.y,1-c*p.z};
            double ci=d.dot(N),eta=n/q,ct=sqrt(1.-eta*eta*(1.-ci*ci)),k=ct-eta*ci;
            V out=d*eta+N*k;
            if(!(ci>0 && ct>0 && out.z>0))return false;
            if(i<=l.s) {
                tangent(px,dx,L,d,N,ci,eta,k,c,out,ct);
                tangent(py,dy,L,d,N,ci,eta,k,c,out,ct);
                if(i==l.s) {
                    double ex=x-p.x,ey=y-p.y;
                    s.aim=sqrt(ex*ex+ey*ey);
                    if(s.aim>5.e-13){
                        double det=px.x*py.y-px.y*py.x;
                        if(!(fabs(det)>1.e-15))return false;
                        X+=(py.y*ex-py.x*ey)/det;
                        Y+=(px.x*ey-px.y*ex)/det;
                        again=true;break;
                    }
                }
            }
            if(i) s.walk=fmin(s.walk,L);
            double h=sqrt(p.x*p.x+p.y*p.y),err=fabs(p.z-sag(c,h));
            if(!isfinite(err) || fabs(c*h)>=1.)return false;
            s.height[i]=h;
            s.cap=fmax(s.cap,err);s.angle=fmin(s.angle,ci);s.trans=fmin(s.trans,ct);s.forward=fmin(s.forward,out.z);
            p.z-=l.t[i]; d=out; n=q; abs=l.al[i][w];
        }
        if(again)continue;
        double L=-p.z/d.z;
        p=p+d*L;
        s.walk=fmin(s.walk,L);
        r={p.x,p.y,d.x,d.y,op+n*L,exp(-.5*(tau+abs*L))};
        s.absorb=r.amp*r.amp; s.steps=j+1;
        return isfinite(r.x)&&isfinite(r.y)&&isfinite(r.op)&&isfinite(r.amp)&&s.absorb>0 &&
           s.walk>=-1.e-8 && s.cap<=1.e-7 && s.aim<=1.e-7;
    }
    return false;
}
D Probe trace(const Config& l,int w,double th,double x,double y,Stats& s) {
    Probe r={};
    if (!shoot(l,w,th,x,y,r,s)) {s.invalid=1; r={};}
    s.total=1;
    return r;
}
D double warp(double a,int mode) {
    #pragma unroll
    for(int i=16;i;i>>=1) {
        double b=__shfl_down_sync(0xffffffffu,a,i);
        a=mode==0?a+b:mode==1?fmin(a,b):fmax(a,b);
    }
    return a;
}
D void flush(Stats& g,Stats& s,int m) {
    bool lead=!(threadIdx.x&31);
    for(int i=0;i<m;i++){double a=warp(s.height[i],2);if(lead)maxD(g.height+i,a);}
    #define F(field,mode,op) { double z=warp(s.field,mode); if(lead) op(&g.field,z); }
    F(aim,2,maxD) F(cap,2,maxD) F(steps,2,maxD)
    F(walk,1,minD) F(angle,1,minD) F(trans,1,minD) F(forward,1,minD) F(absorb,1,minD)
    F(invalid,0,atomicAdd) F(total,0,atomicAdd)
    #undef F
}
// Chief reference, physical grating direction including possible pupil inversion.
extern "C" __global__ void references(Data* d) {
    __shared__ Probe t[9];
    int k=blockIdx.x,h=threadIdx.x;
    const Config& l=d->l;
    Stats s;reset(s);
    if(h<9){
        double v=(h&1?1.:-1.)*(h>4?.9999999:1.);
        bool y=h==1||h==2||h==5||h==6;
        t[h]=trace(l,k%3,(k/3)*10.*PI/180.,(h&&!y)?v:0,y?v:0,s);
    }
    __syncthreads();
    if(!h){
        Ref& r=d->ref[k];
        r.center=t[0];
        r.width[0]=t[1].j-t[2].j; r.width[1]=t[3].i-t[4].i;
        r.R=hypot(l.xp,t[0].y);
        double a=t[5].j-t[6].j,b=t[7].i-t[8].i;
        r.sign[0]=a<0?1.:-1.; r.sign[1]=b<0?1.:-1.;
        if(!(fabs(t[5].i-t[6].i)<=1.e-9 && fabs(t[7].j-t[8].j)<=1.e-9 &&
              fabs(a)>1.e-12 && fabs(b)>1.e-12 && fabs(r.width[0])>.01 &&
              fabs(r.width[1])>.01 && r.R>0)) s.invalid+=1.;
    }
    flush(d->stats,s,l.m);
}
extern "C" __global__ void verify(Data* d,long long base) {
    const Config& l=d->l;
    Stats s;reset(s);
    int h=blockIdx.x*W+threadIdx.x,k=blockIdx.y+base;
    bool fine=gridDim.x==38;
    int az=fine?128:64,rings=fine?32:16,rim=fine?720:256;
    if(h<=az*rings+rim && k<(fine?183:93)) {
        double r=0,a=0;
        if(h<az*rings) {
            r=l.nodes[(fine?16:0)+h/az];
            a=2*PI*(h%az)/az;
        } else if(h<az*rings+rim) {
            r=fine?1.:.999999;
            a=2*PI*(h-az*rings)/rim;
        }
        trace(l,k%3,(k/3)*PI/(fine?360.:180.),r*cos(a),r*sin(a),s);
    }
    flush(d->stats,s,l.m);
}
extern "C" __global__ void distortion(Data* d,double* a) {
    int i=blockIdx.x*W+threadIdx.x;
    const Config& l=d->l;
    Stats s;reset(s);
    if(i<=3000) {
        double th=PI*i/18000.;
        Probe r=trace(l,1,th,0,0,s);
        a[i]=i?r.y/(l.ef*tan(th))-1.:0;
        if(!isfinite(a[i])) s.invalid+=1;
    }
    flush(d->stats,s,l.m);
}
extern "C" __global__ void dist_max(Data* d,const double* a){
    if(threadIdx.x) return;
    int i=0,j=0;
    for(int k=1;k<=3000;k++){
        if(fabs(a[k])>fabs(a[i])) i=k;
        if(k%100==0 && fabs(a[k])>fabs(a[j]))j=k;
    }
    d->dist[0]=a[j];d->dist[1]=j*.01;
    d->dist[2]=a[i];d->dist[3]=i*.01;
}
struct Pixel {double amp,phase;};
// One 256^2 or 512^2 field-colour plane per launch. Never mirror the pupil.
extern "C" __global__ void pupil(Data* d,Pixel* p,long long k) {
    const Config& l=d->l; const Ref& r=d->ref[k];
    int i=blockIdx.x*W+threadIdx.x,n=gridDim.x==512?256:512;
    double u=2.*(i%n)/(n-1)-1.,v=2.*(i/n)/(n-1)-1.;
    Stats s;reset(s);
    Pixel a={0,0};
    if(u*u+v*v<=1.) {
        Probe t=trace(l,k%3,(k/3)*10.*PI/180.,u,v,s);
        double x=t.x-r.center.x,y=t.y-r.center.y,h=x*t.i+y*t.j;
        double c=(x*x+y*y-h*h)/r.R;
        a={t.amp,2.*PI*((t.op-r.center.op)-h+c/(1.+sqrt(1.-c/r.R)))/wl(k%3)};
        if(!isfinite(a.phase)) {s.invalid=1.;a={0,0};}
    }
    p[i]=a;
    flush(d->stats,s,l.m);
}
D double sum(double x,double *work) {
    int h=threadIdx.x;
    x=warp(x,0);
    if(!(h&31))work[h>>5]=x;
    __syncthreads();
    x=h<W/32?work[h]:0.;
    __syncthreads();
    return warp(x,0);
}
constexpr int B=12;
D double offset(const Ref& r,int w,int dir,int n){
    return 20.*wl(w)*(n-1)/fabs(r.width[dir]);
}
// The 4N-padded scalar FFT PSF -> OTF is a linear autocorrelation.
// Compute the two needed integer lags directly, including zero outside the disk.
extern "C" __global__ void correlate(const Data* d,const Pixel* p,double* block,long long k) {
    __shared__ double work[W/32];
    int i=blockIdx.x*W+threadIdx.x,n=gridDim.x==512?256:512;
    const Ref& r=d->ref[k];
    const Probe& ref=d->ref[3*(k/3)+1].center;
    Pixel a=p[i];
    double t[B]={a.amp*a.amp,double(a.amp>0),0,0,0,0,0,0};
    if(a.amp>0) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            double s=offset(r,k%3,j,n),reg=-40.*PI*(j?r.center.x-ref.x:r.center.y-ref.y);
            int lo=(int)floor(s);
            for(int u=0;u<2;u++) {
                int h=lo+u;
                if(!(lo>=0 && lo<n && ((j?i%n:i/n)+h<n))) continue;
                Pixel b=p[i+h*(j?1:n)];
                if(!b.amp) continue;
                double phase=r.sign[j]*(a.phase-b.phase)+reg;
                double frac=u?s-lo:1.-(s-lo);
                double amp=a.amp*b.amp*frac;
                t[2+3*j]+=amp*cos(phase);
                t[3+3*j]+=amp*sin(phase);
                t[4+3*j]+=amp;
                t[8+j]+=.5*frac*sq(a.amp-b.amp);
                t[10+j]+=frac;
            }
        }
    }
    #pragma unroll
    for(int j=0;j<B;j++) {
        double q=sum(t[j],work);
        if(!threadIdx.x) block[B*blockIdx.x+j]=q;
    }
}
extern "C" __global__ void mono(const Data* d,const double* block,double* out,long long k,long long n){
    __shared__ double work[W/32];
    double g[B];
    for(int j=0;j<B;j++) {
        double q=0.;
        for(int i=threadIdx.x;i<n*n/W;i+=W)q+=block[i*B+j];
        g[j]=sum(q,work);
    }
    if(!threadIdx.x) {
        out[12+k]=g[0]/g[1];
        for(int j=0;j<2;j++){
            double* p=out+24+8*(k*2+j);
            double x=g[2+j*3]/g[0],y=g[3+j*3]/g[0];
            p[0]=x;p[1]=y;p[2]=hypot(x,y);p[3]=g[4+j*3]/g[0];
            p[4]=d->ref[k].width[j];p[5]=offset(d->ref[k],k%3,j,n);
            p[6]=j?d->ref[k].center.x:d->ref[k].center.y; p[7]=g[1];
            out[216+2*k+j]=g[8+j]/g[0];
            out[240+2*k+j]=g[10+j]/g[1];
        }
    }
}
extern "C" __global__ void score(Data* d,double* out) {
    if(threadIdx.x)return;
    double m=0,u=0,e=0,t=BIG;
    for(int k=0;k<12;k++) {
        t=fmin(t,out[12+k]);
        if(!(out[12+k]>0 && out[12+k]<=1.00000001))d->bad=1;
    }
    for(int j=0;j<8;j++){
        double x=0,y=0,mag=0,env=0;
        for(int w=0;w<3;w++){
            const double* p=out+24+8*(6*(j/2)+2*w+j%2);
            x+=p[0]; y+=p[1]; mag+=p[2];env+=p[3];
        }
        out[1+j]=hypot(x,y)/3.;
        if(!(out[1+j]>=0 && out[1+j]<=1.00000001))d->bad=1;
        m+=sq(1.-out[1+j]);
        u+=sq(1.-mag/3.);
        e+=sq(1.-env/3.);
    }
    out[0]=m/8.; out[9]=t; out[10]=u/8.; out[11]=e/8.;
}
extern "C" __global__ void report(const Data* d,const double* a,const double* b,double *out,long long full){
    if(threadIdx.x)return;
    const Config& l=d->l; const Stats& s=d->stats;
    double delta=0,slack=BIG; int lim=-1;
    for(int i=0;i<8;i++)delta=fmax(delta,fabs(a[1+i]-b[1+i]));
    for(int i=0;i<l.m;i++) {
        double v=l.rad[i]-s.height[i];
        if(i!=l.s && v<slack){slack=v;lim=i;}
        out[64+i]=s.height[i];out[81+i]=v;
    }
    for(int i=0;i<37;i++)out[i]=d->mech[i];
    for(int i=0;i<4;i++)out[37+i]=d->dist[i];
    out[41]=s.invalid;out[42]=s.total;out[43]=s.walk;out[44]=s.cap;out[45]=s.aim;
    out[46]=s.angle;out[47]=s.trans;out[48]=s.forward;out[49]=s.absorb;out[50]=s.steps;
    out[51]=slack;out[52]=lim;out[53]=delta;
    out[56]=!d->bad && s.invalid==0 && slack>=-1.e-9 && l.rad[l.s]-s.height[l.s]>=-1.e-9;
    out[54]=full && out[56] && d->mech[0] && fabs(d->dist[0])<=.02 && delta<=.005;
    out[55]=out[54] && fabs(d->dist[2])<=.02;
}
// KWp3 input convention. Keep all physical arithmetic, including validation of
// exported glass and the common E3/E4 interface, on the CUDA device.
extern "C" __global__ void build(const double* raw,Input* p,double* flag) {
    if(threadIdx.x)return;
    bool air=raw[34+12*8]==1.;
    p->count=air?16:15;p->stop=raw[33+12*8];p->diam=2.*raw[32];
    bool ok=(air?raw[21]>0.:(raw[5]==raw[6] && raw[21]==0.))&&raw[32]>0;
    double z=0;
    for(int i=0;i<p->count;i++){
        int j=i+(!air&&i>=5);
        Row f={};
        f.R=1./raw[j];f.z=z;f.t=raw[j+16];f.r=raw[32];
        f.glass=(j%2==0);
        z+=f.t;
        if(f.glass){
            const double* rec=raw+33+12*(j/2);
            for(int w=0;w<3;w++){
                f.n[w]=rec[w]; f.al[w]=rec[3+w];
                ok=ok && fabs(rec[w]-rec[6+w])<1.e-11 && fabs(rec[3+w]-rec[9+w])<1.e-11;
            }
        } else for(int w=0;w<3;w++)f.n[w]=1.;
        p->f[i]=f;
    }
    p->zi=z;
    flag[0]=ok;
}
extern "C" __global__ void cover(const Data* d,const Input* p,double* out) {
    if(threadIdx.x)return;
    out[0]=p->diam;out[1]=p->zi;
    for(int i=0;i<p->count;i++) {
        double* o=out+2+4*i;
        o[0]=p->f[i].R;o[1]=p->f[i].t;o[2]=p->f[i].z;
        o[3]=i==d->l.s?d->l.radius:d->stats.height[i]*1.00001+.000120;
    }
}
// Compare archived v2.1.0, W5 or W6 records without host-side optical math.
extern "C" __global__ void compare_reference(const double* ref,const double* a,const double* b,
                                              double* result,long long split) {
    if(threadIdx.x)return;
    for(int j=0;j<2;j++){
        double sum=0,delta=0;
        const double* data=j?b:a;
        for(int i=0;i<8;i++){
            double t=ref[1+8*j+(split?i/2+4*(i%2):i)];
            delta=fmax(delta,fabs(t-data[1+i]));
            sum+=sq(1.-t);
        }
        double ref_score=j?sum/8.:ref[0];
        result[4*j]=ref_score;result[4*j+1]=data[0]-ref_score;
        result[4*j+2]=delta;result[4*j+3]=sum/8.-ref_score;
    }
}
// Exact additive diagnostic. Each cost is summed over 8 axes after combining
// the three colours. The envelope keeps amplitude and lag; free phase keeps
// each monochromatic magnitude. Neither is realizable by independently moving
// the sensor. Values are recorded in dimensionless squared-contrast units.
extern "C" __global__ void contrast_budget(const double* a,double* costs){
    int k=threadIdx.x;
    if(k>=8) return;
    double f=0.,u=0.;
    for(int w=0;w<3;w++){
        const double* v=a+24+8*(6*(k/2)+2*w+k%2);
        f+=v[3];u+=v[2];
    }
    double am=sq(1.-f/3.)/8.,mp=sq(1.-u/3.)/8.,total=sq(1.-a[1+k])/8.;
    costs[4*k]=am;costs[4*k+1]=mp-am;costs[4*k+2]=total-mp;costs[4*k+3]=total;
    if(!k) {
        costs[32]=a[11];costs[33]=a[10]-a[11];costs[34]=a[0]-a[10];costs[35]=a[0];
        double loss[4]={0.,0.,0.,0.},flat=0.;
        for(int j=0;j<8;j++) {
            double overlap=0.,amp=0.,mag=0.,grad=0.;
            for(int w=0;w<3;w++){
                int h=6*(j/2)+2*w+j%2;
                const double* p=a+24+8*h;
                overlap+=a[240+h]/3.; grad+=a[216+h]/3.;
                mag+=p[2]/3.; amp+=p[3]/3.;
            }
            double m=a[1+j], weight=(1.-m)/8.;
            flat+=sq(1.-overlap)/8.;
            loss[0]+=weight*(1.-amp-grad); loss[1]+=weight*grad;
            loss[2]+=weight*(amp-mag); loss[3]+=weight*(mag-m);
        }
        costs[40]=flat;
        for(int i=0;i<4;i++){
            costs[36+i]=loss[i]/a[0]; costs[41+i]=loss[i];
        }
    }
}
