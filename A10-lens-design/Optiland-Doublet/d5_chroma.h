// Exact finite-dispersion matching of two spectral functionals.
// Unknown front element and air gap, fixed d-line (u,z,B,k).
// Input [nF,nd,nC,mF,md,mC, u,z,B,k, sensor, target0,target1, weights0[3],weights1[3]].
// Match the AXIAL column and CHIEF column independently or two on
// the same column. The weights may represent different combinations.
struct Chroma5{
    double n,m,u,z,B,k,A,delta;
    // Row [offset, coefficient of X or r, coefficient of Eo or El].
    D5 void column(double N,double M,double* o,double* l)const{
        double q=(N-1.)/(n-1.), t=(M-1.)/(m-1.);
        double d=(N-n)/((n-1.)*N);
        double Q3=(u-z)/B,Q4=(1.+z)/A;
        double a1=1.-delta*t*Q4,b=a1*k*m/M+delta,a=a1-b*t*Q3;
        double beta=b+a*(B-1.)/u;
        o[0]=a+beta*q*u;o[1]=beta*q*d;o[2]=-a*q*d/u;
        l[0]=beta;l[1]=beta*(1.+d)+a*n/(N*u);l[2]=-a*d/u;
    }
    D5 bool back(double Y,double r,double limit,const double*o,const double*l,int mode,double*w)const{
        double h=(r+Y*(1.+r))/u;
        if(!(fabs(h)>1.e-11&&fabs(h)<limit))return false;
        double x=Y/h,g=(B-1.-Y)/u,v=1.+r,Q2=x*v-u;
        if(!(fabs(x)<limit&&fabs(g)<limit&&fabs(r)<limit))return false;
        double X=x*r,Eo=Y*((n-1.)*u+X),El=Y*(n-1.+n*r);
        double L0=mode==2?r:X,L1=mode==2?El:Eo;
        double R0=mode==1?X:r,R1=mode==1?Eo:El;
        double err=fabs(o[0]+o[1]*L0+o[2]*L1)+fabs(l[0]+l[1]*R0+l[2]*R1);
        err+=fabs(B*v-(h+g*v)*u-1.);
        w[0]=h;w[1]=g;w[2]=k;w[3]=z;w[4]=A;
        w[5]=-x/(n-1.);w[6]=Q2/(1.-n);w[7]=(u-z)/(B*(m-1.));w[8]=(1.+z)/(A*(1.-m));
        w[9]=err;
        return err<2.e-8;
    }
    D5 int solve(const double*d,int mode,double limit,double*w)const{
        if(!(fabs(B)>1.e-10&&fabs(u)>1.e-10&&A>1.e-8&&k>0.))return 0;
        double o[3]={-d[11],0.,0.},l[3]={-d[12],0.,0.};
        for(int j=0;j<3;j++){
            double ax[3],lat[3];column(d[j],d[3+j],ax,lat);
            for(int s=0;s<3;s++){
                o[s]+=d[13+j]*(mode==2?lat[s]:ax[s]);
                l[s]+=d[16+j]*(mode==1?ax[s]:lat[s]);
            }
        }
        double s=n-1.;
        if(mode){
            double det=o[1]*l[2]-o[2]*l[1];
            if(!(fabs(det)>1.e-23))return 0;
            double a=(o[2]*l[0]-o[0]*l[2])/det;
            double b=(o[0]*l[1]-o[1]*l[0])/det;
            double Y,r;
            if(mode==1){
                if(!(fabs(s*u+a)>1.e-14))return 0;
                Y=b/(s*u+a);
                double den=u*Y-a*(1.+Y);
                if(!(fabs(den)>1.e-14))return 0;
                r=a*Y/den;
            }else{
                r=a;
                if(!(fabs(s+n*r)>1.e-14))return 0;
                Y=b/(s+n*r);
            }
            return back(Y,r,limit,o,l,mode,w);
        }
        // r = -N(Y)/L(Y), h = (Y*L-(1+Y)*N)/(u*L).
        // The nominal cubic term cancels identically.
        double p0=-l[0],p1=l[1]-l[0]-s*l[2],p2=l[2];
        double c=o[0]*p0,b=o[0]*p1+u*(s*o[2]*p0-o[1]*l[0]);
        double a=o[0]*p2+u*(s*o[2]*p1-s*o[1]*l[2]-o[2]*l[0]);
        double disc=b*b-4.*a*c;
        if(!(disc>=0.))return 0;
        double q=-.5*(b+copysign(sqrt(disc),b)),Y[2];int nroot=0,ok=0;
        if(a!=0.&&fabs(q/a)<limit)Y[nroot++]=q/a;
        if(q!=0.&&fabs(c/q)<limit&&disc>0.)Y[nroot++]=c/q;
        for(int j=0;j<nroot;j++){
            double rden=l[1]+n*l[2]*Y[j];
            if(!(fabs(rden)>1.e-16))continue;
            double r=-(l[0]+s*l[2]*Y[j])/rden;
            if(back(Y[j],r,limit,o,l,mode,w+10*ok))ok++;
        }
        return ok;
    }
};
D5 int match_one5(const double*d,int mode,double limit,double*w){
    Chroma5 t={d[1],d[4],d[6],d[7],d[8],d[9],d[8]+d[7]*d[9],d[10]};
    return t.solve(d,mode,limit,w);
}
#ifdef __CUDACC__
extern "C" __global__ void match_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<N)count[j]=match_one5(d+19*j,mode,limit,w+20*j);
}
#else
extern "C" void match_all5(const double*d,int N,int mode,double limit,double*w,int* count){
    for(int j=0;j<N;j++)count[j]=match_one5(d+19*j,mode,limit,w+20*j);
}
#endif
