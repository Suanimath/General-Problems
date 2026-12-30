// d5_quartic.h is prepended to the translation unit.
// Deterministic proposals, one per ordered spectral pair per epoch.
D5 unsigned int d5mix(unsigned int u){
    u^=u>>16;u*=0x7feb352du;u^=u>>15;u*=0x846ca68bu;return u^(u>>16);
}
struct D5Rand{
    unsigned int p;
    D5 double unit(){p+=0x9e3779b9u;return ((double)d5mix(p)+.5)*2.3283064365386963e-10;}
    D5 double sym(){return unit()*2.-1.;}
    D5 double normal(){return (sym()+sym()+sym()+sym())*.8660254037844386;}
};
D5 double d5sg(double c,double radius){return c*radius*radius/(1.+sqrt(max(1.e-12,1.-c*c*radius*radius)));}
extern "C" __global__ void propose(const double *G,const int *ix,int count,int base,int epoch,int seed,int M,
        double *X,int *I,int *slot,double *meta,int *stats,int *size,int stopmode){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    int row=k+base;
    int i=ix[row/M],j=ix[row%M];
    if(i==j)return;
    const double *f=G+3*i,*s=G+3*j;
    double n=f[1],m=s[1],q=((n-1)/(f[0]-f[2]))/((m-1)/(s[0]-s[2]));
    bool neg=q<1.;
    D5Rand rng{d5mix(row^(d5mix((unsigned int)epoch+1345157u*(unsigned int)seed)))};
    int mode=epoch%12;
    double x,y,Z,S,C,R;
    double ys=neg?1.:-1.;
    double para=q/fabs(1-q);
    if(mode==0 || mode==1 || mode==2){
        // Low-order start and two finite-aperture scales.
        x=neg?-.11-1.9*rng.unit():-.13-1.3*rng.unit();
        y=ys*min(para*(.82+.69*rng.unit()),.35+4.7*rng.unit());
        double u=mode==0?0.:(mode==1?.5:1.);
        Z=u*.012*rng.normal();R=u*.015*rng.normal();
        S=u*(-.33+.51*rng.normal());C=u*(-.2+.44*rng.normal());
    }else if(mode==3 || mode==4 || mode==5){
        // Increase coverage of both signs of first curvature, near-collimation
        // and optically long designs. The upper limits here set search effort only.
        x=(mode==3?.002+2.8*rng.unit():(mode==4?-3.6*rng.unit():.55*rng.sym()));
        y=ys*exp(log(.09)+4.36*rng.unit());
        double u=mode==5?.1:1.;
        Z=u*.026*rng.normal();R=u*.033*rng.normal();
        S=u*(-.3+1.*rng.normal());C=u*(-.15+1.1*rng.normal());
    }else{
        // Reference moment continuation with jitter in both momenta.
        bool rear=(mode==7 || mode==9 || mode==11);
        double w=mode<8?.16:(mode<10?.45:.8);
        double x0=neg?(rear?-1.527:-.335):(rear?-.935:-.534);
        double y0=neg?(rear?.563:1.907):(rear?-2.208:-2.281);
        double q0=neg?(rear?.2411:.6203):(rear?2.1676:2.0418);
        double factor=para*fabs(1-q0)/q0;
        double t=mode<8?.32:(mode<10?.7:.12);
        x=x0*exp(w*rng.normal());
        y=y0*exp(w*.58*rng.normal())*pow(min(2.6,max(.3,factor)),t);
        Z=(neg?(rear?-.0024:.0043):(rear?.0154:.011))+.014*w*rng.normal();
        R=(neg?(rear?-.0013:.0071):(rear?.018:.018))+.019*w*rng.normal();
        S=(neg?(rear?-.321:-.596):(rear?-.197:-.174))+.55*w*rng.normal();
        C=(neg?(rear?-.517:-.250):(rear?-.355:.051))+.45*w*rng.normal();
    }
    double inp[9]={n,m,q,x,y,Z,S,R,C},roots[32];
    int nr=d5do(inp,16.,roots);
    atomicAdd(stats+(neg?0:8),nr);
    for(int p=0;p<nr;p++){
        int off=neg?0:8;
        double *r=roots+p*8;
        double z=r[0],E=r[1],g=r[2],U=r[3],a=r[4],b=r[5],A=r[6];
        if(!(a>.02 && b>.02 && A>.41 && A<15 && E>.0001 && E<24. && U>.0001 && U<24. && g>=-.001 && g<6.))continue;
        atomicAdd(stats+off+1,1);
        const double F=100.999993;
        double c1=-x/((n-1)*F), c2=(y-x)/((n-1)*a*F), c3=(y-z)/((m-1)*b*F), c4=-(z+1)/((m-1)*A*F);
        double T=E*n*F,D=U*m*F,B=g*F;
        double pow2=(c3-c4)+D*(m-1)/m*c3*c4;
        if(!(y*pow2>0.))continue;
        atomicAdd(stats+off+2,1);
        double r1=max(1.,a)*6.25,r2=max(b,A)*6.25;
        if(!(max(fabs(c1),fabs(c2))*r1<1.14 && max(fabs(c3),fabs(c4))*r2<1.14))continue;
        if(B+d5sg(c3,min(r1,r2))-d5sg(c2,min(r1,r2))<-1.)continue;
        atomicAdd(stats+off+3,1);
        double petz=((c1-c2)*(n-1)/n+(c3-c4)*(m-1)/m)*F;
        int target=stopmode;
        if(target==-1)target=c1>0.?10:0;
        if(target==-2)target=c4<0.?11:3;
        if(target==-3)target=rng.unit()<.5?1:2;
        if(target==-4){
           int a=(int)(rng.unit()*7.);
           target=a<5?a:(a==5?(c1>0.?10:0):(c4<0.?11:3));
        }
        if((target==10&&c1<0.)||(target==11&&c4>0.))continue;
        double l=target==4?rng.unit():.5;
        int u=atomicAdd(size,1);
        slot[u]=target;
        I[2*u]=i;I[2*u+1]=j;
        double *v=X+9*u,*d=meta+12*u;
        v[0]=100*c1;v[1]=100*c2;v[2]=100*c3;v[3]=max(.200001,T*.1);v[4]=max(.000001,B*.1);
        v[5]=max(.200001,D*.1);v[6]=0.;v[7]=l;v[8]=F-100.;
        d[0]=x;d[1]=y;d[2]=z;d[3]=A;d[4]=petz;d[5]=q;
        d[6]=Z;d[7]=S;d[8]=R;d[9]=C;d[10]=epoch;d[11]=row;
    }
}
