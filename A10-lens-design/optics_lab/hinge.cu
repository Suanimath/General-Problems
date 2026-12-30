// Analytical two-gap replacement. Compiled together with optics_lab/matrix.cuh.
// x[] uses the 86-wide W6 chart, with the shared stop duplicated at 5,6.
// Positions and all optical arithmetic are in millimetres, FP64 on device.
struct Chief {
    double z[86];
};
struct PairRoots {double z[2]; int n;};
__device__ inline PairRoots roots2(double a,double b,double c){
    PairRoots y={{0.,0.},0};
    if(fabs(a)<1.e-15){
        if(fabs(b)>1.e-15){y.z[0]=-c/b;y.n=1;}
        return y;
    }
    double h=b*b-4.*a*c;
    if(h<0.)return y;
    double q=-.5*(b+copysign(sqrt(h),b));
    y.z[0]=q/a;y.n=1;
    if(q!=0.&&h>0.){y.z[1]=c/q;y.n=2;}
    return y;
}
__device__ inline double riH(const Chief& l,int k,int w=1){
    if(k==5)return l.z[37+3*2+w];
    return k<0||(k&1)?1.:l.z[37+3*(k/2)+w];
}
__device__ inline double phiH(const Chief& l,int k){
    return (riH(l,k)-riH(l,k-1))*l.z[k];
}
__device__ inline double petH(const Chief& l,int k){
    return l.z[k]*(1./riH(l,k-1)-1./riH(l,k));
}
__device__ inline Mat fullH(const Chief& l,int w){
    Mat m=eye();
    for(int k=0;k<16;k++)if(k!=5)
        m=step(l.z[k],l.z[16+k],riH(l,k-1,w),riH(l,k,w))*m;
    return m;
}
__device__ inline double sqH(double x){return x*x;}
__device__ inline double sagH(double c,double r){
    return c*r*r/(1.+sqrt(fmax(0.,1.-sqH(c*r))));
}
__device__ inline double seqH(unsigned n,unsigned p){
    double x=0.,v=1.;
    for(;n;n/=p){v/=double(p);x+=v*(n%p);}
    return x;
}
__device__ inline double petEquation(Mat N,Mat M,double f,double t,double a,double n,double m,double P){
    // P is the four-face Petzval requirement. t = a*u+n*v.
    // f is the sum of the two internal powers.
    return N.b*(P-f/m)-(N.a-M.a)/a-(N.d-M.d)/n-M.c*t/(a*n);
}
__device__ inline Mat innerH(double s,double b,double t,double x,double y){
    return travel(t)*power(y)*travel(b)*power(x)*travel(s);
}
__device__ inline double errH(Mat p,Mat q){
    return fmax(fmax(fabs(p.a-q.a),fabs(p.b-q.b)),fmax(fabs(p.c-q.c),fabs(p.d-q.d)));
}
__device__ inline void putH(Chief& l,const double* tab,int slot,int k){
    for(int j=0;j<3;j++){
        l.z[37+slot*3+j]=tab[6*k+j];
        l.z[61+slot*3+j]=tab[6*k+j+3];
    }
}
// flags: 1 no Petzval solution, 2 no length solution, 3 singular,
// 4 nonphysical, 5 cap, 6 edge/gap, 7 closure error, 8 retained.
// Each point has two alternatives for the central back power and two for length.
extern "C" __global__ void hinge(const Chief* seed,const double* catalog,
     const int* ids,const double* radii,const Mat* ref,int count,int offset,int mode,
     unsigned long long* flags,double* info,Chief* out){
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=count*4)return;
    int j=h/4,root=(h>>1)&1,ell=h&1;
    int pick=j+offset+1;
    double* d=info+12*h;
    for(int k=0;k<12;k++)d[k]=0.;
    d[0]=1.e65;
    const Chief& f=seed[0];
    Chief v=f;
    const int* id=ids+8*j;
    for(int e=0;e<8;e++)putH(v,catalog,e,id[e]);
    for(int e=1;e<=6;e++)if(e!=2&&e!=3&&e!=4){
        int k=e*2;
        double ratio=(riH(f,k)-1.)/(riH(v,k)-1.);
        v.z[k]*=ratio;
        v.z[k+1]*=ratio;
        v.z[16+k]*=riH(v,k)/riH(f,k);
    }
    double a=riH(v,6),m=riH(v,8),n=riH(v,10);
    bool gray=m<1.6;
    bool pilot=(mode<0);
    double kappa=seqH(pick,2),l=seqH(pick,3);
    double c5=pilot?f.z[5]:f.z[5]*(1.-.16*kappa*kappa);
    v.z[5]=v.z[6]=c5;
    double s=pilot?f.z[23]:.0006+(gray?3.8:.78)*l*l;
    double t=pilot?f.z[25]:.001+3.4*sqH(seqH(pick,5));
    double t5=pilot?f.z[24]:2.00002+3.2*sqH(seqH(pick,7));
    double b=t5/m;
    double c8=pilot?f.z[8]:-.149+.105*seqH(pick,11);
    double x=(m-1.)*c8;
    double P=0.,T=0.;
    for(int k=0;k<16;k++){
        T+=f.z[k+16];
        if(k<6||k>10)T-=v.z[k+16];
        if(k!=5){
            P+=petH(f,k);
            if(k<7||k>10)P-=petH(v,k);
        }
    }
    T-=s+t+t5;
    // M is the prescribed transfer from just after the NEW stop interface
    // through the thickness of E6, excluding E6's rear power.
    Mat M=power(phiH(f,6)-phiH(v,6));
    M=travel(f.z[22]/riH(f,6))*M;
    for(int k=7;k<=10;k++)
        M=travel(f.z[16+k]/riH(f,k))*power(phiH(f,k))*M;
    double y;
    if(mode==1||mode==-1){
        Mat N0=innerH(s,b,t,x,0.),N1=innerH(s,b,t,x,1.);
        double c=petEquation(N0,M,x,T,a,n,m,P);
        double aa=-(N1.b-N0.b)/m;
        double bb=petEquation(N1,M,x+1.,T,a,n,m,P)-c-aa;
        PairRoots r=roots2(aa,bb,c);
        if(r.n<=root){atomicAdd(flags+1,1ULL);return;}
        y=r.z[root];
    }else y=pilot?phiH(f,9):(1.-m)*(-.046+.151*(seqH(pick,13)+root)*.5);
    Mat N=innerH(s,b,t,x,y);
    // B - A*u - D*v + C*u*v = N.b, with a*u+n*v = T.
    PairRoots lengths=roots2(-M.c*n,M.a*n-M.d*a+M.c*T,a*(M.b-N.b)-M.a*T);
    if(lengths.n<=ell){atomicAdd(flags+2,1ULL);return;}
    if(fabs(N.b)<1.e-10){atomicAdd(flags+3,1ULL);return;}
    double w=lengths.z[ell],u=(T-n*w)/a;
    double p=(N.a-M.a+M.c*w)/N.b,q=(N.d-M.d+M.c*u)/N.b;
    v.z[7]=p/(1.-a);v.z[8]=c8;v.z[9]=y/(1.-m);v.z[10]=q/(n-1.);
    v.z[22]=a*u;v.z[23]=s;v.z[24]=t5;v.z[25]=t;v.z[26]=n*w;
    double dp=p/a+q/n+(x+y)/m-P;
    double rim=0.,bad=0.,shape=0.,err=0.,ttl=0.,cap=0.;
    for(int k=0;k<16;k++){
        ttl+=v.z[k+16]-f.z[k+16];
        if(k==5)continue;
        double r=radii[k];
        cap=fmax(cap,fabs(v.z[k])*r);
        if(k<15){
            double low=(k&1)?.0003:2.;
            bad=fmax(bad,low-v.z[k+16]);
            r=fmin(r,radii[k+1]);
            double thick=v.z[k+16]-sagH(v.z[k],r)+sagH(v.z[k+1],r);
            rim=fmax(rim,((k&1)?.0003:1.)-thick);
        }
        shape+=sqH((v.z[k]-f.z[k])*13.)+sqH((v.z[k+16]-f.z[k+16])*.14);
        err=fmax(err,fmax(fabs(v.z[k]-f.z[k]),fabs(v.z[k+16]-f.z[k+16])));
    }
    if(!pilot){
        if(!(bad<.42&&u>0.&&w>0.)){atomicAdd(flags+4,1ULL);return;}
        if(!(cap<1.024)){atomicAdd(flags+5,1ULL);return;}
        if(!(rim<.50)){atomicAdd(flags+6,1ULL);return;}
    }
    Mat d0=fullH(v,1);
    double check=errH(d0,ref[1]);
    double color=0.;
    for(int z=0;z<3;z+=2){
        Mat l0=fullH(v,z);
        color+=sqH((l0.a-ref[z].a)*3.1)+sqH((l0.b-ref[z].b)*.58);
    }
    double key=color+sqH(dp*1.4)+2.e-6*shape+.0008*(bad*bad+rim*rim)+.01*sqH(fmax(cap-1.,0.));
    if(!(fabs(ttl)<1.e-8&&check<1.e-9&&isfinite(key))||
           ((mode==1||mode==-1)&&fabs(dp)>1.e-10)){
        atomicAdd(flags+7,1ULL);return;
    }
    d[0]=key;d[1]=dp;d[2]=check;d[3]=ttl;d[4]=color;d[5]=shape;
    d[6]=bad;d[7]=rim;d[8]=cap;d[9]=err;d[10]=p;d[11]=q;
    out[h]=v;
    atomicAdd(flags+8,1ULL);
}
