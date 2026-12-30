// Used after trial4 and before its one optical evaluation. Same data layout on both devices.
SM5 double vecmax5(const double*v,int n){
    double r=0.;for(int j=0;j<n;j++)r=fmax(r,fabs(v[j]));return r;
}
// pos = 0 is disabled, -1 is a valid rejection, +1 is an accepted trial.
// At the next iteration both cases re-interpolate at the new base.
extern "C" __global__ void keep5(const double*x,const double*T,const int*S,const double*V,const double*U,
    const int*status,const int*shortok,int B,int reps,int M,double mu,
    double*prev,double*dir,int*pos,int*count){
    int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=B)return;
    pos[b]=0;
    int p=7+(S[b]==4);
    if(status[b*reps]<1||shortok[b]<1)return;
    const double *r=V+b*reps*M,*u=U+b*M;
    bool accept=cost(u,M-NC,mu)<cost(r,M-NC,mu);
    double *a=dir+b*NZ;
    for(int j=0;j<p;j++){
        int k=col(S[b],j);
        a[j]=((T[b*9+k]-x[b*9+k])/ls[k])*(accept?-1.:1.);
    }
    if(!(dot(a,a,p)>4.e-10))return;
    pos[b]=accept?1:-1;
    if(accept&&count[b*8+7]>0)++count[b*8+6];
    const double*other=accept?r:u;
    for(int i=0;i<M;i++)prev[b*M+i]=other[i];
}
// For each candidate compute b and c directly. Extra residual storage is linear in M.
extern "C" __global__ void bend5(const double*Y,const int*status,const int*S,int B,int reps,int M,
    const double*prev,const double*dir,const int*pos,double h,int mode,double*delta){
    int b=blockIdx.x,t=threadIdx.x;
    if(b>=B||!pos[b]||(mode==1&&pos[b]>0))return;
    int p=7+(S[b]==4);
    const double *r=Y+b*reps*M,*a=dir+b*NZ;
    for(int j=0;j<=p;j++)if(status[b*reps+j]<1)return;
    for(int i=t;i<M;i+=blockDim.x){
        double d=prev[b*M+i]-r[i];
        for(int j=0;j<p;j++)d-=a[j]*((r[i+(j+1)*M]-r[i])/h);
        delta[b*M+i]=d;
    }
}
extern "C" __global__ void contract5(const double*Y,const int*status,const int*S,int B,int reps,int M,
    const int*pos,const double*delta,double h,int mode,double*prod){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    int u=b%(NZ+2);b/=NZ+2;
    if(b>=B||!pos[b]||(mode==1&&pos[b]>0))return;
    int p=7+(S[b]==4);
    if(u>=p&&u<NZ)return;
    for(int j=0;j<=p;j++)if(status[b*reps+j]<1)return;
    const double *r=Y+b*reps*M,*z=delta+b*M;
    double v=0.;
    if(u==NZ)v=dot(r,z,M-NC);
    else if(u==NZ+1)v=dot(z,z,M-NC);
    else for(int i=0;i<M-NC;i++)v+=z[i]*((r[i+(u+1)*M]-r[i])/h);
    prod[b*(NZ+2)+u]=v;
}
extern "C" __global__ void correct5(const double*x,const int*S,const double*Y,const int*status,
        const double*normal,double*T,const double*lm,int B,int reps,int M,double h,double mu,double limit,
        double eps,const double*dir,const int*pos,const double*delta,const double*prod,int mode,double cap,int*count){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    int* ct=count+b*8;ct[7]=0;
    if(!mode||!pos[b]||(mode==1&&pos[b]>0))return;
    const int s=S[b],p=7+(s==4);
    for(int j=0;j<=p;j++)if(status[b*reps+j]<1)return;
    const double *base=Y+b*reps*M+M-NC,*v=normal+b*reps*reps;
    const double *a=dir+b*NZ,*gb=prod+b*(NZ+2),*c=delta+b*M+M-NC;
    const double l=dot(a,a,p);
    if(!(l>4.e-10&&lm[b]<1.e4))return;
    double H[NZ][NZ]={},g[NZ]={},A[NC*NZ],d[NZ]={},e[NZ]={};
    double* t=T+b*9;
    for(int i=0;i<p;i++){
        g[i]=v[i+1];
        for(int j=0;j<p;j++)H[i][j]=v[(i+1)*reps+1+j];
        const double *y=base+(i+1)*M;
        for(int k=0;k<NC;k++)A[k*NZ+i]=(y[k]-base[k])/h;
        int ci=col(s,i);d[i]=(t[ci]-x[b*9+ci])/ls[ci];
        e[i]=a[i]/l;
    }
    ++ct[0];
    double t0=dot(e,d,p);
    Curve5 curve;
    curve.setup(H,g,A,base,e,gb,c,gb[NZ],gb[NZ+1],mu,lm[b],p);
    double ref=curve.value(d,t0);
    Record5 q;q.reset();
    if(mode<=2){
        bool ok=curve.follow(-cap,cap,q,64);
        ct[2]+=q.regions;ct[3]+=q.solves;ct[4]+=q.changes;
        if(!ok){++ct[1];return;}
        for(int j=0;j<p;j++)d[j]=q.v[j];
    }else{
        double sl[NC],u[NZ],J[NC*NZ],K[NZ][NZ];
        // Mode 3 freezes the quadratic term. Mode 4 relinearizes at the GN trial.
        double l0=fmin(cap,fmax(-cap,t0)),u0=mode==4?-l0*l0:l0*l0,v0=mode==4?2.*l0:0.;
        for(int j=0;j<p;j++){
            u[j]=g[j]+gb[j]*u0+v0*e[j]*(gb[NZ]+u0*gb[NZ+1]);
            for(int k=0;k<p;k++)K[j][k]=H[j][k]+v0*(e[j]*gb[k]+e[k]*gb[j]+v0*e[j]*e[k]*gb[NZ+1]);
            for(int k=0;k<NC;k++)J[k*NZ+j]=A[k*NZ+j]+v0*c[k]*e[j];
        }
        for(int k=0;k<NC;k++)sl[k]=base[k]+u0*c[k];
        if(!step(K,u,J,sl,mu,lm[b],p,d)){++ct[1];return;}
    }
    double longest=vecmax5(d,p);
    if(!(longest<1.3*limit))return;
    double ratio=fmin(1.,limit/fmax(longest,1.e-30));
    for(int j=0;j<p;j++){
        int k=col(s,j);
        double y=x[9*b+k],z=y+ratio*ls[k]*d[j];
        if(k==0&&s==10)z=fmax(z,1.e-6);
        if(k==3||k==5)z=fmax(z,.2+eps*.1);
        if(k==4)z=fmax(z,eps*.1);
        if(k==7)z=fmin(1.,fmax(0.,z));
        if(k==8)z=fmin(1.-eps,fmax(-1.+eps,z));
        d[j]=(z-y)/ls[k];
    }
    double tau=dot(e,d,p);
    if(fabs(tau)>cap+1.e-6||!(curve.value(d,tau)<ref))return;
    ++ct[5];ct[7]=1;
    for(int j=0;j<p;j++){
        int k=col(s,j);
        t[k]=x[b*9+k]+d[j]*ls[k];
    }
}
