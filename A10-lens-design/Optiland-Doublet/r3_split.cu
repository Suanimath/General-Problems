// Air-space split. A unit of length is one C-line focal length.
// The pupil grid has two Gauss nodes in r^2 and six mirrored azimuths.
// Before ranking, eliminate the physical detector position from the real rays.
DEV bool profile3(const double *n,const double *m,const double *c,const double *d,
                  bool front,const double *nodes,double eps,double &best,double &focus,
                  double &penalty,double &plain){
    double R[4]={},E=0.,H=0.,K=0.;
    for(int f=0;f<3;f++){
        double angle=f*.0261799387799149437,sa=sin(angle),ca=cos(angle);
        double My=0.,Mt=0.,e=0.,h=0.,l=0.;
        for(int k=0;k<3;k++){
            double eta[4]={1./n[k],n[k],1./m[k],m[k]};
            for(int j=0;j<6;j++){
                const double *q=nodes+3*j;
                double x=q[0]*6.25,y=q[1]*6.25;
                if(!front)y-=sa/ca*sag(c[0],sqrt(x*x+y*y));
                Ray r={x,y,0.,sa,ca};
                for(int i=0;i<4;i++) if(!pass(r,c[i],d[i],eta[i],R[i]))return false;
                double s=r.l/r.n,t=r.m/r.n,w=q[2]/3.;
                // Subtract the d paraxial height first to avoid subtracting
                // two O(10^1) quantities to recover an O(10^-6) variance.
                y=r.y-100.99995*sa/ca;
                My+=w*y;Mt+=w*t;
                e+=w*(r.x*r.x+y*y);
                h+=w*(r.x*s+y*t);
                l+=w*(s*s+t*t);
            }
        }
        E+=e-My*My;H+=h-My*Mt;K+=l-Mt*Mt;
    }
    if(!(K>1.e-9))return false;
    double D=fmax(60.-d[3],-H/K);
    if(!(fabs(D)<2.8))return false;
    double r1=1.006*sqrt(fmax(R[0],R[1])),r2=1.006*sqrt(fmax(R[2],R[3]));
    if(fmax(fabs(c[0]),fabs(c[1]))*r1>.99 || fmax(fabs(c[2]),fabs(c[3]))*r2>.99)return false;
    double rg=fmin(r1,r2);
    double g=d[1]+sag(c[2],rg)-sag(c[1],rg);
    double e1=d[0]+sag(c[1],r1)-sag(c[0],r1);
    double e2=d[2]+sag(c[3],r2)-sag(c[2],r2);
    if(g<-.8||e1<0.||e2<0.)return false;
    penalty=eps*(fmax(-g,0.)+fmax(1.-e1,0.)+fmax(1.-e2,0.)+fmax(2.-d[0],0.)+fmax(2.-d[2],0.));
    plain=sqrt(fmax(0.,(E+D*(2.*H+D*K))/3.))*1.e3;
    best=plain+penalty;
    focus=D;
    return isfinite(best);
}

extern "C" __global__ void split3(const double* G,const int* P,const double* params,
  const double* nodes,int count,int explicit_data,int style,double *out,int *code){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    const double *n=G+3*P[id*2],*m=G+3*P[id*2+1];
    const double *r=params+id*6;
    double a,t,p,g,k,h;
    double q=(n[2]-1.)*(m[0]-m[2])/((m[2]-1.)*(n[0]-n[2]));
    bool rev=q>1.;
    if(explicit_data){
        a=r[0];t=r[1];p=r[2];g=r[3];k=r[4];h=r[5];
    }else{
        double w,frac;
        // Proposals use the longitudinal colour identity to bias the power.
        // The actual lens uses the two finite wavelengths, not this estimate.
        if(style==0){
           a=.53+.36*r[0];t=.43+1.32*r[1];w=.55+.54*r[2];
           frac=.0005+.17*r[3]*r[3];
        }else if(style==1){
           a=.22+.78*r[0];t=.02*exp(4.95*r[1]);w=.48+1.8*r[2]*r[2];
           frac=.0001+.8*r[3]*r[3]*r[3];
        }else if(style==2){
           a=1.+1.45*r[0]*r[0];t=.12*exp(3.56*r[1]);w=.57+1.95*r[2];
           frac=.0004+.78*r[3]*r[3];
        }else if(style==3){
           a=.58+.26*r[0];t=.82+.72*r[1];w=.56+.35*r[2];
           frac=.002+.11*r[3];
        }else if(style==4){
           a=.45+.77*r[0];t=.03*exp(4.4*r[1]);w=.555+.33*r[2];
           frac=.0000001+.021*r[3];
        }else{
           a=.30+1.3*r[0];t=.18*exp(2.9*r[1]);w=.595+1.28*r[2];
           frac=.01+.42*r[3];
        }
        double b=a+frac*(a/q-a);
        p=-((1.-a)*(1.-a)/t+q*w)/(a-q*b);
        g=(a-b)/p;
        k=1.+.001*(r[4]-.29);
        h=-.63*(k-1.)+.0003*(r[5]-.58);
        if(style==1||style==5){
           k=1.+.0024*(r[4]-.39);
           h=.0016*(r[5]-.53);
        }
        if(style==3){
           k=1.+.00046*(r[4]-.12);
           h=-.62*(k-1.)+.00012*(r[5]-.65);
        }
    }
    int j=2*id;
    code[j]=code[j+1]=-1;
    if(!(a>0. && t>0. && fabs(p)<18. && g>=0.))return;
    double c0=(1.-a)*n[2]/(t*(n[2]-1.));
    double c1=(c0-p/(n[2]-1.))/a;
    double aF=1.-t*c0*(n[0]-1.)/n[0];
    double pF=(n[0]-1.)*(c0-aF*c1);
    double b=a-g*p,B=aF-g*pF;
    if(!(b>.015 && fabs(c0)<16.4 && fabs(c1)*a<17.3))return;
    double R=(m[0]-1.)/(m[2]-1.),mu=m[2]/m[0];
    double alpha=R*B/b,beta=alpha*p-pF;
    double d1=mu*alpha-k,d0=mu*beta,W=k*(b+h)-B;
    double e1=b*d1+W,e0=b*d0;
    double j1=e1+h*d1,j0=e0+h*d0;
    double qa=alpha*e1-R*k*j1;
    double qb=(beta+k)*e1+alpha*e0-R*k*(j0+j1);
    double qc=(beta+k)*e0-R*k*j0;
    double delta=qb*qb-4.*qa*qc;
    code[j]=code[j+1]=-2;
    if(!(delta>=0.))return;
    double tt=-.5*(qb+copysign(sqrt(delta),qb));
    for(int l=0;l<2;l++){
        int ix=j+l;
        code[ix]=-3;
        double v=l==0?tt/qa:qc/tt;
        double den=d1*v+d0;
        double u=m[2]*W/den,A=(e1*v+e0)/den;
        if(!(A>.47&&A<12.&&u>.003&&u<24.))continue;
        double c2=-(v+p)/((m[2]-1.)*b),c3=-(v+1.)/((m[2]-1.)*A);
        double nd=n[1],md=m[1];
        double ad=1.-t*c0*(nd-1.)/nd;
        double pd=(nd-1.)*(c0-ad*c1);
        double bd=ad-g*pd,vd=-pd-(md-1.)*bd*c2;
        double Ad=bd+u*vd/md,Fd=-vd-(md-1.)*c3*Ad;
        double pd2=(md-1.)*(c2-c3+(md-1.)*u*c2*c3/md);
        code[ix]=-4;
        if(!(Fd>.74&&Fd<1.27&&Ad>.566&&((pd>0.)==rev)&&((pd2<0.)==rev)))continue;
        double gapF=k*(A+h)-(B+u*(alpha*v+beta)/m[0]);
        double valF=-(alpha*v+beta)-(m[0]-1.)*c3*(B+u*(alpha*v+beta)/m[0]);
        if(!(fabs(gapF)<1.e-8&&fabs(k-valF)<1.e-8))continue;
        double f=100.99995,scale=f*Fd;
        double c[4]={c0/scale,c1/scale,c2/scale,c3/scale};
        double d[4]={t*scale,g*scale,u*scale,f*Ad};
        bool front=c0>=0.;
        double cost,D,penalty,plain;
        code[ix]=-5;
        if(!profile3(n,m,c,d,front,nodes,4.,cost,D,penalty,plain))continue;
        code[ix]=front?10:0;
        double *x=out+ix*16;
        x[0]=100.*c[0];x[1]=100.*c[1];x[2]=100.*c[2];x[3]=.1*d[0];
        x[4]=.1*d[1];x[5]=.1*d[2];x[6]=10.*D;x[7]=.5;x[8]=f-100.;
        x[9]=cost;x[10]=penalty;x[11]=A;x[12]=h*scale;x[13]=plain;
        x[14]=gapF;x[15]=k-valF;
    }
}

