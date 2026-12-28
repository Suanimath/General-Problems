// Two closed-form transports. No diffraction or clipping approximations in
// generation. The companion driver uses the same merit for the two starts.
extern "C" __global__ void match(const double*G,const int*id,const double*x,const double*anchor,
  const double*d,int B,double*out,int*counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B)return;
    double *base=out+i*9,*newz=base+9*B;
    const double*g=G+3*id[2*i],*h=G+3*id[2*i+1];
    double n=g[1],r=h[1],I=(g[0]-g[2])/(n-1.),J=(h[0]-h[2])/(r-1.);
    for(int j=0;j<9;j++)base[j]=x[j];
    for(int j=0;j<2;j++)base[j]*=(anchor[0]-1.)/(n-1.);
    base[2]*=(anchor[1]-1.)/(r-1.);
    base[3]*=n/anchor[0];base[5]*=r/anchor[1];
    for(int j=0;j<9;j++)newz[j]=base[j];
    counts[i]=0;
    double a=d[0],b=d[1],A=d[2],E=d[3],f=d[4],z=d[5],m=d[6];
    double U=(1.-a)*(1.-a)/(E*n),D=a*I-b*J;
    if(fabs(D)<1.e-13 || fabs(a*b)<1.e-13)return;
    double alpha=(z-U*I-A*J/f)/D,beta=-(b-A)*(b-A)*J/D;
    double M=a*b*m-b*E*z-b*(a-1.)*I/n+J*(a-b)*b-J*a*(A-b)/r;
    double N=-J*a/(f*r);
    double P=N*alpha,Q=M*alpha+N*beta-J*(a-b)*A/f,R=M*beta-J*(a-b)*(b-A)*(b-A);
    double disc=Q*Q-4.*P*R;
    if(!(disc>=0.))return;
    double v=-.5*(Q+copysign(sqrt(disc),Q)),best=1.e30;
    for(int j=0;j<2;j++){
        double u=j==0?v/P:R/v;
        if(!(u>1.&&u<2000.))continue;
        double p=alpha+beta/u,gap=(a-b)/p;
        if(!(gap>=0.&&gap<2000.&&fabs(p)<.25&&(I-J)*p<0.))continue;
        double c0=(1.-a)/(E*(n-1.));
        double c1=(c0-p/(n-1.))/a;
        double c2=((b-A)*r/u-p)/((r-1.)*b);
        double c3=((b-A)*r/u-1./f)/((r-1.)*A);
        if(!(fabs(c0)<.16&&fabs(c1)<.16&&fabs(c2)<.25&&fabs(c3)<.25))continue;
        double chi=c2-c3+(r-1.)*u/r*c2*c3;
        if(!((I-J)*chi>0.))continue;
        counts[i]++;
        // Use only Gaussian distances to choose a sheet, not a second trace.
        double val=fabs(log((u*.1)/base[5]))+fabs(log((gap+1.)/(10.*base[4]+1.)));
        if(val<best){
            best=val;
            newz[0]=100.*c0;newz[1]=100.*c1;newz[2]=100.*c2;
            newz[3]=.1*E*n;newz[4]=.1*gap;newz[5]=.1*u;
        }
    }
}
