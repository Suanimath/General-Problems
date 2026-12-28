// Fourth-order Fermat path. r is pupil height, s is the sine of object angle.
// 8 W4 = S |r|^4 + 4 C (r.s)|r|^2 + 2 Z |r|^2 |s|^2 + 4 L (r.s)^2 + ...
struct Fermat {
    double S,C,Z,L;
    __device__ void mix(double k,double x,double y,double u,double v) {
        S+=k*x*x*u*u;
        C+=k*.5*x*u*(x*v+y*u);
        Z+=k*.5*(x*x*v*v+y*y*u*u);
        L+=k*x*y*u*v;
    }
    __device__ void face(double n,double m,double c,double d,double &x,double &y,double &v,double &w) {
        double phi=(m-n)*c;
        mix(-phi*c*c,x,y,x,y);
        mix(-2.*n*c,x,y,v/n,w/n);
        v-=phi*x;w-=phi*y;
        mix(2.*m*c,x,y,v/m,w/m);
        mix(-m*d,v/m,w/m,v/m,w/m);
        x+=d*v/m;y+=d*w/m;
    }
};
__device__ double sag4(double c,double r) {
    return c*r*r/(1.+sqrt(fmax(1.e-5,1.-c*c*r*r)));
}
struct Choice {
    // Coefficients for E(sin^2), E(sin^4), Var(sin^2) and 6.25 mm EPD radius.
    double S,C,Z,L,Rs,Rc,Rz,Rl;
    double n,m,P,Q,J,K,a,b,A,e,g,d,h2,h3,f;
    double score,stop,frac; int slot;
    __device__ void evaluate(double shift, int mode, double fraction) {
        double dp=(S*shift-2.*C)*shift;
        double Cs=C-S*shift, Zs=Z+dp, Ls=L+dp;
        double v=Rs*S*S+Rc*Cs*Cs+Rz*(Zs+Ls)*(Zs+Ls)+Rl*Ls*Ls;
        double cost=v*f*f*1.e6;
        if (!(cost<score)) return;
        double t=.0524078;
        double r1=fmax(6.25+t*fabs(shift),6.25*a+t*fabs(e-shift*a));
        double r2=fmax(6.25*b+t*fabs(h2-shift*b),6.25*A+t*fabs(h3-shift*A));
        if (fmax(fabs(P),fabs(Q))*r1>.964 || fmax(fabs(J),fabs(K))*r2>.964) return;
        if (n*e+sag4(Q,r1)-sag4(P,r1)<.5 || m*d+sag4(K,r2)-sag4(J,r2)<.5) return;
        double radius=fmin(r1,r2);
        if (g+sag4(J,radius)-sag4(Q,radius)<-.30) return;
        if (mode==4) {
            double rs=(a+fraction*(b-a))*6.25;
            if (fraction*g-sag4(Q,fmin(rs,r1))<-.12 || (1.-fraction)*g+sag4(J,fmin(rs,r2))<-.12) return;
        }
        score=cost;slot=mode;stop=shift;frac=fraction;
    }
    __device__ void gap(double s){
        if (!(s>e/a && s<h2/b)) return;
        double dlt=(s-e/a)*a*b/g;
        double x=dlt*a/(b+dlt*(a-b));
        if(x>0.&&x<1.)evaluate(s,4,x);
    }
    __device__ void choose(int forced){
        double st=h3/A;
        score=1.e100;slot=-1;
        if(forced==0||forced==1)evaluate(0., P>0.?10:0,.5);
        if(forced==0||forced==2)evaluate(st,K<0.?11:3,.5);
        if(forced==0||forced==3){
            evaluate(e/a,1,.5);evaluate(h2/b,2,.5);
            gap(.5*(e/a+h2/b));
            if (fabs(S)>1.e-18){
                gap(C/S);
                double target=(2.*Rz*(L-Z)-.5*Rc*S)/(4.*Rz+Rl);
                double dis=C*C-S*(L-target);
                if(dis>=0.){gap((C-sqrt(dis))/S);gap((C+sqrt(dis))/S);}
            }
        }
    }
};
// Deterministic stratification over index in the list of all ordered pairs,
// four achromatic coordinates and their near-boundary regimes.
extern "C" __global__ void generate(const double *spec,const int *pairs,const double *random,
    int B,int count,long long offset,int style,int forced,
    double *z,int *s,double *cost,double *abc) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=B)return;
    int pos=(int)((offset+j)%count);
    int i0=pairs[2*pos],i1=pairs[2*pos+1];
    double n=spec[2*i0],m=spec[2*i1],q=spec[2*i0+1]/spec[2*i1+1];
    cost[j]=1.e30;s[j]=-1;
    if(fabs(q-1.)<.0002)return;
    const double *rnd=random+6*j;
    double a,A,r,eta;
    int petz=style/10; style=style%10;
    if(style==0) {
        a=.22+1.32*rnd[0];A=.592+.85*rnd[1];
        r=exp(-7.5+7.42*rnd[2]);eta=exp(-8.+7.95*rnd[3]);
    }else if(style==1){
        a=.45+.53*rnd[0];A=.592+.47*rnd[1];
        r=exp(-4.+3.79*rnd[2]);eta=exp(-5.7+5.48*rnd[3]);
    }else if(style==2){
        a=exp(-2.45+3.94*rnd[0]);A=exp(-.52+2.7*rnd[1]);
        r=exp(-8.+7.95*rnd[2]);eta=rnd[3]*.9998;
    }else if(style==3){
        a=1.+(rnd[4]>.55?1.:-1.)*exp(-6.+5.75*rnd[0]);A=.592+1.17*rnd[1];
        r=exp(-13.+12.8*rnd[2]);eta=exp(-10.+9.92*rnd[3]);
    }else if(style==4){
        a=1.01+3.6*rnd[0];A=.592+3.75*rnd[1];
        r=exp(-6.5+6.44*rnd[2]);eta=exp(-8.+7.9*rnd[3]);
    }else if(style==5){
        a=.094+.85*rnd[0];A=.592+2.0*rnd[1];
        r=exp(-6.5+6.44*rnd[2]);eta=exp(-8.+7.92*rnd[3]);
    }else{
        a=rnd[0];A=rnd[1];r=rnd[2];eta=rnd[3];
    }
    double b=a+(a/q-a)*eta;
    double f=100.9,F=1./f;
    double goal=0.;
    if (petz>0) {
        // Exact Petzval closure on the simultaneous primary-color manifold.
        if(petz==2)goal=-.001+.005*rnd[4];
        if(petz==3)goal=.004+.0035*rnd[4];
        if(petz==4)goal=.007777844818487194;
        if(petz==5)goal=-.00025+.01045*rnd[4];
        double D=(1./(n*a)-1./(m*b))/(a-q*b);
        double k=F*(1./(m*A)+1./b)-goal;
        double G=1./(A*b)+q*D,H=q/a+q*D-G;
        double u=f*(b-A-m/(q*a)*(b*(a-1.)/n+(b-a)*a));
        double v=-f*m/(q*a)*(b-a)*(q*b-a);
        double L=A*F*u+(b-A)*(b-A),M=A*F*v;
        double aa=-v*k-H*M,bb=k*(v-u)-G*M-H*L,cc=k*u-G*L;
        double disc=bb*bb-4.*aa*cc;
        if (disc<0.) return;
        double c0=-.5*(bb+copysign(sqrt(disc),bb));
        double r1=c0/aa,r2=cc/c0;
        bool ok1=(r1>1.e-10&&r1<1.-1.e-9),ok2=(r2>1.e-10&&r2<1.-1.e-9);
        if(!ok1&&!ok2)return;
        r=(ok1&&(!ok2||rnd[5]<.5))?r1:r2;
    }
    double t2=f*(b-A-m/(q*a)*(b*(a-1)/n+(b-a)*(a+r*(q*b-a))));
    if (t2<1.65)return;
    double W=A*F+(b-A)*(b-A)/t2,U=r/(1-r)*q*W;
    double t1=(1.-a)*(1.-a)/U;
    if(t1<1.65||t1>7500.)return;
    double p=-(U+q*W)/(a-q*b),g=(a-b)/p,e=t1/n,d=t2/m;
    if(g<0.||g>7500.||d>6000.)return;
    double P=(1.-a)/e,Q=(p-P)/a,J=((b-A)/d-p)/b,K=(F-(b-A)/d)/A;
    double phi=J+K-d*J*K;
    if(phi*(1.-q)<=0.)return;
    P/=(n-1.);Q/=1.-n;J/=m-1.;K/=1.-m;
    if (fmax(fabs(P),fabs(Q))*fmax(1.,a)*6.25>.964 ||
        fmax(fabs(J),fabs(K))*fmax(b,A)*6.25>.964)return;
    double h2=(b*e+g)/a,h3=(A*h2+d)/b;
    Fermat T={0.,0.,0.,0.};
    double x=1.,y=0.,v=0.,w=1.;
    T.face(1.,n,P,t1,x,y,v,w);
    T.face(n,1.,Q,g,x,y,v,w);
    T.face(1.,m,J,t2,x,y,v,w);
    T.face(m,1.,K,A*f,x,y,v,w);
    constexpr double a15=.026176948307873153,a30=.052335956242943835;
    constexpr double e2=(a15*a15+a30*a30)/3.;
    constexpr double e4=(a15*a15*a15*a15+a30*a30*a30*a30)/3.;
    constexpr double R2=6.25*6.25;
    Choice test={T.S,T.C,T.Z,T.L,R2*R2*R2/144.,R2*R2*e2/6.,R2*(e4-e2*e2)/8.,R2*e4/8.,
        n,m,P,Q,J,K,a,b,A,e,g,d,h2,h3,f};
    test.choose(forced);
    if(test.slot<0)return;
    if(petz>0&&fabs((T.L-T.Z)-goal)>1.e-8)return;
    s[j]=test.slot;cost[j]=sqrt(test.score);
    double vals[]={P*100.,Q*100.,J*100.,t1*.1,g*.1,t2*.1,0.,test.frac,f-100.};
    for(int k=0;k<9;k++)z[j*9+k]=vals[k];
    double info[]={test.stop,T.S,T.C,T.Z,T.L,a,b,A,r,eta};
    for(int k=0;k<10;k++)abc[10*j+k]=info[k];
}
