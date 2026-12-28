// One model per reflection orbit. Output is scattered back to all the
// original rounded nodes and original weights before any reduction.
extern "C" __global__ void few(const double*x,const double*glass,int n,
             const double*pad,const double*angle,double*out){
    int z=blockIdx.x*blockDim.x+threadIdx.x,iz=z/1072,i=iz/3,k=iz%3,j=z%1072;
    if(i>=n)return;
    const double*t=pad+5*j;
    int f=int(t[4]);
    I si=f?loadI(angle+4*f):I(0.);
    I co=f?loadI(angle+4*f+2):I(1.);
    ApertureModel A;couplet::V<AM> image;
    bool ok=A.open(x,glass+6*i)&&model_ray(A,k,loadI(t),loadI(t+2),si,co,1,image);
    double*p=out+38*z;
    if(!ok){p[18]=p[37]=-1.;return;}
    saveA(p,image.x);saveA(p+19,image.y);
}
extern "C" __global__ void scatter(const double*models,const int*perm,const double*dir,
                                    int n,double*out){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    int i=z/9216,k=(z/1024)%3,f=(z/3072)%3,q=z%1024;
    if(i>=n)return;
    int pos=f==0?q/64:16+(f-1)*528+perm[2*q];
    const double*a=models+((i*3+k)*1072+pos)*38;
    double*b=out+38*z;
    if(a[18]<0.||a[37]<0.){b[18]=b[37]=-1.;return;}
    for(int j=0;j<2;j++){
        const double*u=a+19*(f>0?j:0);
        double*v=b+19*j;
        I s=f==0?loadI(dir+4*q+2*j):I(j==0&&perm[2*q+1]?-1.:1.);
        for(int l=0;l<18;l+=2){
            I c=s*loadI(u+l);v[l]=c.a;v[l+1]=c.b;
        }
        v[18]=outmul(absmax(s),u[18]);
    }
}

