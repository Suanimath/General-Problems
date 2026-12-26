// Generalized Robert-Asselin-Williams update in each independent mode.
// beta is repurposed as stepsize. No change in the spatial discretization.
extern "C" __global__ void leap(
        int B,int code,int stage,int U,int P,int R,double dt,
        const int *offset,const Z *spectrum,const Z *phase,const double *info,
        const double *obs,const double *linear,const double *addend,const double *force,
        Z *w,Z *acc,Z *probe,double damp,double speed,double nu) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*U) return;
    int j=i%U,b=i/U;
    Z p=crop(code,j,i,b,P,R,offset,spectrum,phase);
    double lambda=obs[b*STRIDE+LAMBDA],gamma=obs[b*STRIDE+GAMMA];
    double q=info[Q*U+j],s=0.;
    if(code==LEITH) s=-lambda*q;
    else if(code==JH) s=lambda*q*(gamma-q);
    else if(code==FAST||code==BALANCE) s=gamma-lambda*info[DAMP*U+j];
    Z u=w[i],rhs=add(p,times(u,s));
    if(stage<0) {
        probe[i]=raw(code)?times(rhs,info[FILTER*U+j]):rhs;
        return;
    }
    rhs.x+=force[j];
    bool first=obs[b*STRIDE+NSTEP]==0.;
    Z x=first?u:acc[i];
    double h=first?.5*dt:dt,r=h*(nu*q+.1);
    Z y=times(add(times(x,1.-r),times(rhs,2*h)),1./(1.+r));
    if(first) { acc[i]=u; w[i]=y; return; }
    double alpha=speed==0.?.53:1./(1.+sqrt(fmax(0.,1.-speed*speed*dt*dt*q)));
    Z d=times(add(add(x,y),times(u,-2.)),.5*damp);
    acc[i]=add(u,times(d,alpha));
    w[i]=add(y,times(d,alpha-1.));
}
