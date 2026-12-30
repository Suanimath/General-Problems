// Invert both F-C measurements at the reference d focal surface, then
// fit a single scaled Seidel component. No conic surfaces or index sorting.
// The row is [nF,nd,nC,mF,md,mC, c1,c2,t, S,Q,P, F0-C0,F1-C1].
// Solve delta=d0+d1 G, L=l0+l1 G. G is changed to physical air gap g.
struct Back5 {
    double n,m,c1,c2,t,x,h,u,v,S,Q,P,d0,d1,l0,l1,p0;
    D5 void init(const double*w){
        n=w[1];m=w[4];c1=w[6];c2=w[7];t=w[8];
        x=-(n-1.)*c1;h=1.+t*x;
        u=x+(n-1.)*c2*h;v=1.+(n-1.)*c2*t;
        double a=x+n*c2*h,b=1.+n*c2*t,al=-x/(n*n),be=h*(x/(n*n)-u);
        S=al*c1*c1+be*a*a-w[9];Q=al*c1+be*a*b-w[10];
        P=(n-1.)*(c1-c2)/n-w[11];
        double R[2][4]={{0.,0.,0.,-w[12]},{0.,0.,0.,-w[13]}};
        for(int j=0;j<=2;j+=2){
            double N=w[j],M=w[j+3],r=(M-1.)/(m-1.),e=(m-M)/(m-1.);
            double s=t*n/N,p=-(N-1.)*c1,sign=1.-j;
            for(int k=0;k<2;k++){
                double H=k?s:1.+p*s,U=(k?1.:p)+(N-1.)*c2*H;
                R[k][0]-=sign*e*r*H/M;
                R[k][1]+=sign*e*U;
                R[k][2]+=sign*e*U/M;
                R[k][3]+=sign*((1.-r*(1.+u))*H+h*U);
            }
        }
        double det=R[0][0]*R[1][2]-R[1][0]*R[0][2];
        d0=(R[0][2]*R[1][3]-R[1][2]*R[0][3])/det;
        d1=(R[0][2]*R[1][1]-R[1][2]*R[0][1])/det;
        l0=(R[1][0]*R[0][3]-R[0][0]*R[1][3])/det;
        l1=(R[1][0]*R[0][1]-R[0][0]*R[1][1])/det;
        p0=1.+u-d0/(m-1.);
    }
    D5 void build(int mode,double*p)const{
        // Polynomial basis in g. V=ell*a, Z=z*V. Mode 2 never divides
        // by u. A common polynomial denominator is a*V^2 in modes 0-2.
        const double w=m-1.,m2=m*m,m3=m*m2,iv=1./(m2*w*w);
        const double a[2]={1.,d1/w},d[2]={d0,d1*(1.+u)},B[2]={h,u},b[2]={t,v};
        const double V[3]={l0,l0*a[1]+l1*p0-d0/w,-d[1]/w};
        const double Z[3]={u*V[0]-d0*h,u*V[1]-d0*u-h*d[1],u*V[2]-u*d[1]};
        double av[3]={v*V[0]-t*d0,v*V[1]-v*d0-t*d[1],v*V[2]-v*d[1]};
        double ab[3]={h,u+h*a[1],u*a[1]},ac[3]={t,v+t*a[1],v*a[1]};
        for(int i=0;i<7;i++)p[i]=0.;
        if(mode==3){
            for(int j=0;j<3;j++){
                double M=m*V[j]+Z[j];
                for(int k=0;k<3;k++)p[j+k]+=P*(ab[k]*M+Z[j]*V[k]);
                for(int k=0;k<2;k++)p[j+k]+=((1.+u)*a[k]*M+d[k]*Z[j])/m;
            }
            return;
        }
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            double VV=V[i]*V[j],VZ=V[i]*Z[j],ZZ=Z[i]*Z[j];
            double Hz=iv*(m*V[i]+Z[i])*(m2*V[j]+Z[j]);
            if(mode==2){
                double Ta=iv*(m3*(1.+u*u*u)*VV+m*(m2+m+1.)*(1.-u*u)*VZ+(m2+m+1.)*(1.+u)*ZZ);
                for(int k=0;k<2;k++)p[i+j+k]+=a[k]*((u*Q-v*S)*VV-Ta);
                p[i+j]-=w*p0*Hz;
                continue;
            }
            double C=iv*(m3*m*(1.+u*u*u)*VV+m2*(2.*m+1.)*(1.-u*u)*VZ+(m2+2.*m)*(1.+u)*ZZ);
            if(mode==0){
                for(int k=0;k<3;k++)p[i+j+k]+=ab[k]*C+Z[k]*Hz;
                for(int k=0;k<2;k++)p[i+j+k]+=a[k]*S*VV;
            }else{
                for(int k=0;k<3;k++)p[i+j+k]+=ac[k]*C+av[k]*Hz;
                double diff=w*iv*(m3*(u*u-1.)*VV-m*(m+1.)*(1.+u)*VZ);
                for(int k=0;k<2;k++)p[i+j+k]+=a[k]*(Q*VV+diff);
            }
        }
    }
    D5 void recover(double g,double*y)const{
        double G=g*p0/(1.+d1*g/(m-1.)),d=d0+d1*G,ell=l0+l1*G-g*d/(m-1.);
        double c=d/ell,B=h+u*g,z=u-c*B,k=ell/(m+z),A=B+z*k;
        y[0]=t;y[1]=g;y[2]=k;y[3]=z;y[4]=A;y[5]=c1;y[6]=c2;
        y[7]=c/(m-1.);y[8]=-(1.+z)/(A*(m-1.));y[9]=B;
    }
};
#ifdef __CUDACC__
extern "C" __global__ void affine5(const double*x,double*Y,int*size,int count,int mode){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=count)return;
#else
extern "C" void affine5(const double*x,double*Y,int*size,int count,int mode){
    for(int i=0;i<count;i++){
#endif
    Back5 b;b.init(x+14*i);
    double eq[7],res[6];
    b.build(mode,eq);
    int r=mode==3?scan5<4>(eq,-1.e-8,8.,res):mode==2?scan5<5>(eq,-1.e-8,8.,res):scan5<6>(eq,-1.e-8,8.,res);
    size[i]=r;
    for(int j=0;j<r;j++)b.recover(res[j],Y+i*60+10*j);
#ifndef __CUDACC__
    }
#endif
}
