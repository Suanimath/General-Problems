// Invert all four elemental chromatic sensitivities (K,L,R,S).
// mode 0 adds Petzval and height A, mode 1 adds z and height,
// mode 2 adds a prescribed x and z (no polynomial). Normalised f=1.
// Uses the root-search helpers at the start of d5_quartic.h.
struct Spectral5{
    double n,m,K,L,R,S,P,A;
    D5 void polynomial(double *p,int mode) const{
        const double u[2]={K,-L},r[2]={K,-1./n},s[2]={K,-1./n-L};
        double ur[3]={},u1r[3]={},F[3]={},T[3]={},X[3]={},D[3]={},C[4]={},B[3]={};
        for(int j=0;j<6;j++)p[j]=0.;
        for(int j=0;j<2;j++){
            F[j]+=R*(s[j]+L*u[j]);
            X[j]+=(m*A*P-1.)*r[j];B[j]-=R*r[j];
            u1r[j]+=r[j];
            for(int k=0;k<2;k++){
                ur[j+k]+=u[j]*r[k];
                u1r[j+k]+=u[j]*r[k];
                X[j+k]+=m*A/n*u[j]*s[k]-u[j]*r[k];
            }
        }
        X[2]+=m*A/n*L;
        for(int j=0;j<3;j++){
            F[j]-=S*ur[j];
            T[j]=F[j]+u1r[j];
            D[j]=T[j]-X[j]/m;
            B[j]+=A*F[j];
            C[j]+=R*(ur[j]+X[j]);
            for(int k=0;k<2;k++)C[j+k]+=A*u[k]*u1r[j];
        }
        if(mode==1){
            for(int j=0;j<3;j++){
                p[j]+=R*(ur[j]+P*T[j]/(1.+P/m))+A*F[j]*P;
                if(j<2)p[j]-=R*P*r[j];
                for(int k=0;k<2;k++)p[j+k]+=A*u[k]*u1r[j];
            }
        }else{
            for(int j=0;j<3;j++)for(int k=0;k<4;k++){
                p[j+k]+=D[j]*C[k];
                if(k<3)p[j+k]+=B[j]*X[k];
            }
        }
    }
    D5 bool recover(double x,int mode,double *out)const{
        const double u=K-x*L,r=K-x/n,s=r-x*L;
        if(!(fabs(s)>1.e-11&&fabs(r)>1.e-11))return false;
        const double h=L/s,H=r/s,v=(s+L*u)/r,q2=(x-u)/H;
        const double p=(q2-x)/n,F=v*R-u*S,T=F+u+1.,X=m*A*(P-p)-u-1.;
        double z=mode==0?X/(T-X/m):P;
        if(!(fabs(1.+z/m)>1.e-10&&fabs(z)<1.e4))return false;
        const double q3=mode==2?-(u*(u+1.)+F*z)/R:(u-z+T*z/(1.+z/m))/A;
        if(!(fabs(q3)>1.e-10))return false;
        const double k=T/(q3*(1.+z/m));
        const double a=mode==2?(u-z+k*z*q3)/q3:A;
        const double B=a-k*z;
        const double g=fabs(v*R)>fabs(u)?(k*(1.+z/m)+B*S-h*R)/(v*R):(B-H)/u;
        if(!(fabs(B)>1.e-10&&fabs(a)>1.e-10&&fabs(g)+fabs(h)+fabs(k)<1.e6))return false;
        const double b=h+g*v,q4=(z+1.)/a;
        const double w=k*(1.+z/m);
        double err=fabs(H+g*u-B)+fabs(B*v-b*u-1.)+fabs(u-B*q3-z)+fabs(x-H*q2-u);
        err+=fabs(u*H-h*x*x/n-K)+fabs(h*(u-x/n)-L);
        err+=fabs(B*(u+1.)+w*z+R)+fabs(b*(u+1.)+w*(1.+b*z)/B+S);
        if(!mode)err+=fabs(p+(q3+q4)/m-P);
        out[0]=h;out[1]=g;out[2]=k;out[3]=z;out[4]=a;
        out[5]=-x/(n-1.);out[6]=q2/(1.-n);out[7]=q3/(m-1.);out[8]=q4/(1.-m);out[9]=err;
        return err<1.e-7;
    }
    D5 int solve(int mode,double limit,double *out)const{
        if(mode==2)return recover(A,mode,out)?1:0;
        if(!(fabs(A)>1.e-10&&(mode!=1||fabs(1.+P/m)>1.e-10)))return 0;
        double c[6]={},crit[4],d[5],z[5];
        polynomial(c,mode);
        for(int j=0;j<5;j++)d[j]=(j+1)*c[j+1];
        int nc=d5roots(d,limit,crit);
        int nr=d5isolate<5>(c,crit,nc,limit,z);
        int count=0;
        for(int j=0;j<nr;j++)if(recover(z[j],mode,out+10*count))count++;
        return count;
    }
};
D5 int colour_one5(const double*d,int mode,double limit,double*out){
    Spectral5 s={d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7]};
    return s.solve(mode,limit,out);
}
#ifdef __CUDACC__
extern "C" __global__ void colour_all5(const double*d,int N,int mode,double limit,double*out,int* count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<N)count[j]=colour_one5(d+8*j,mode,limit,out+50*j);
}
#else
extern "C" void colour_all5(const double*d,int N,int mode,double limit,double*out,int* count){
    for(int j=0;j<N;j++)count[j]=colour_one5(d+8*j,mode,limit,out+50*j);
}
#endif

