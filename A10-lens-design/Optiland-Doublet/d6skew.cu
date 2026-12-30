// Third vertex frame. Every skew input here is on the legal plane stop.
// Reconstruct a rear face from exact angular momentum, not paraxial power alone.
struct TSkew{
    O6Skew cap;
    double theta,x;
    int w;
    FDEV bool init(const double*z,const double*g,int ray){
        // Input z is the real scaled optimization vector.
        double s[10];
        if(!(z[0]>=0.&&model_atlas(z,g,s)))return false;
        w=ray%3;theta=(ray/6==1?1.5:3.)*.017453292519943295;
        x=(ray/6==1?.618:.80)*6.25;
        double y=(ray/3%2?.50:-.50)*6.25;
        XState u={{x,y,0.},{0.,sin(theta),cos(theta)}};
        double A=1.,C=0.,m=1.;
        for(int j=0;j<3;j++){
            int k=j==0?0:3;
            double h=j==1?1.:g[k+w],n=j==1?1.:g[k+1],t=j==2?0.:s[4+j];
            XStep info;
            if(!xStep(u,s[j],h,t,info,true))return false;
            C-=(n-m)*s[j]*A;A+=t*C/n;m=n;
        }
        return cap.set(u,g[4],A,C,s[9]);
    }
};
KERN void dsRef(const double*X,const double*G,double*targets,int*bad){
    int k=threadIdx.x;
    if(k>=24)return;
    TSkew d;const double*z=X+9*(k/12),*g=G+6*(k/12);
    double b=0.,h=0.,s=0.,q=0.,r[16]={},t=z[5]*10.;
    if(!d.init(z,g,k%12)||!d.cap.exit(t,q,b,h,s)){atomicAdd(bad,1);return;}
    int raw=0,checks=0;
    int n=d.cap.roots(q,2.,240.,r,raw,checks);
    double err=1.e30,dx=fabs(q*h+d.x*sin(d.theta));
    for(int i=0;i<n;i++)err=fmin(err,fabs(r[4*i]-t));
    double Q=-(d.x*sin(d.theta))/((100.+z[8])*tan(d.theta));
    double*p=targets+10*k;
    p[0]=q;p[1]=Q;p[2]=b;p[3]=h;p[4]=err;p[5]=dx;p[6]=raw;p[7]=n;p[8]=checks;p[9]=t;
    if(!(err<2.e-6&&dx<1.e-10))atomicAdd(bad,1);
}
// Both arms use screen6sg, including its common sensor refocus. One retains
// the transported thickness. The other requires a real forward skew root.
KERN void dsTrial(int N,int start,int count,int reference_mode,const double*targets,
                const double*X,const double*G,double*row,int*meter){
    int id=threadIdx.x+blockIdx.x*blockDim.x;
    if(id>=count)return;
    id+=start;
    int group=id/N,i=id%N,b=group/2;
    int seed=(4*b+2*(group%2)+1)*N+i;
    const double*z=X+9*seed,*g=G+6*seed;
    double*v=row+12*id;
    v[0]=v[1]=1.e75;
    int*stats=meter+10*group;
    atomicAdd(stats,1);
    double s[10];if(!(z[0]>=0.&&model_atlas(z,g,s)))return;
    double t0=s[6],q0=s[7]-.1*z[6];
    int r=0;
    v[0]=screen6sg(s,g,10,r);
    v[2]=10.*(s[7]-q0);v[4]=t0;
    atomicAdd(stats+1,r);if(v[0]<1.e40)atomicAdd(stats+2,1);
    TSkew cap;int k=i%12;
    if(!cap.init(z,g,k))return;
    int raw=0,checks=0;
    double tar=targets[10*(12*b+k)+reference_mode],a[16];
    int n=cap.cap.roots(tar,2.000005,240.,a,raw,checks);
    atomicAdd(stats+3,raw);atomicAdd(stats+4,n);atomicAdd(stats+5,n>1);
    atomicAdd(stats+6,checks);atomicAdd(stats+7,1);
    v[10]=n;v[11]=k;
    for(int j=0;j<n;j++){
        double x[9];for(int o=0;o<9;o++)x[o]=z[o];x[5]=.1*a[j*4];
        if(!model_atlas(x,g,s))continue;
        double para=s[7]-.1*x[6];
        int ray=0;
        double merit=screen6sg(s,g,10,ray);
        atomicAdd(stats+8,ray);
        if(merit<v[1]){
            v[1]=merit;v[3]=10.*(s[7]-para);v[5]=s[6];
            v[6]=a[j*4+1];v[7]=a[j*4+2];v[8]=a[j*4+3];v[9]=fabs(tar*v[7]+cap.x*sin(cap.theta));
        }
    }
    if(v[1]<1.e40)atomicAdd(stats+9,1);
}
KERN void dsSelect(int N,int L,int salt,const double*X,const double*G,const int*ids,const double*rows,
         double*out,double*glass,int*pair,int*slot,int*index,int*fail){
   int chunk=blockIdx.y,j=blockIdx.x,t=threadIdx.x,arm=chunk%2,group=chunk/2;
   int best=-1;double score=1.e50;
   for(int u=t;u*L<N;u+=128){
        int i=u*L+(j+37*u+salt)%L;
        if(i>=N)continue;
        int k=N*group+i;const double*r=rows+12*k;
        if(!(r[0]<1.e40&&r[1]<1.e40))continue;
        if(before6(r[arm],i,score,best)){best=i;score=r[arm];}
   }
   __shared__ double val[128];__shared__ int ix[128];
   minimum6(score,best,val,ix);
   if(t)return;
   int i=ix[0];if(i<0){atomicAdd(fail,1);return;}
   int d=chunk*L+j,k=group*N+i,h=(group*2+1)*N+i;
   index[d]=k;
   for(int u=0;u<9;u++)out[d*9+u]=X[h*9+u];
   out[d*9+5]=.1*rows[k*12+4+arm];out[d*9+6]=rows[k*12+2+arm];
   for(int u=0;u<6;u++)glass[6*d+u]=G[6*h+u];
   for(int u=0;u<2;u++)pair[2*d+u]=ids[2*h+u];
   slot[d]=10;
}

