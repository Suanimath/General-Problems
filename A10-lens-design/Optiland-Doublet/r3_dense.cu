// All positive-weight rays plus the zero-weight chief and both rim nodes.
// One CTA per field-wavelength block of 128 rays, front vertex stop only.
DEV double addwarp(double x){
    #pragma unroll
    for(int a=16;a>0;a/=2)x+=__shfl_down_sync(0xffffffff,x,a);
    return x;
}
DEV double maxwarp(double x){
    #pragma unroll
    for(int a=16;a>0;a/=2)x=fmax(x,__shfl_down_sync(0xffffffff,x,a));
    return x;
}
extern "C" __global__ void rays5(const double *z,const double*glass,const double*nodes,
    const double*ang,int N,int chunks,double*out){
    int tid=threadIdx.x;
    int chk=blockIdx.x%chunks,u=blockIdx.x/chunks;
    int i=u/9,k=u%3,field=u%9/3,j=chk*128+tid;
    z+=i*9;glass+=i*6;out+=blockIdx.x*10;
    int lane=tid%32,warp=tid/32;
    double N1=glass[1],N2=glass[4];
    double c[4]={.01*z[0],.01*z[1],.01*z[2],0.};
    double d[4]={10.*z[3],10.*z[4],10.*z[5],0.};
    double F=100.+z[8],A=1.,v=0.;
    double ni[4]={1.,N1,1.,N2};
    #pragma unroll
    for(int l=0;l<3;l++){
        v-=c[l]*(ni[l+1]-ni[l])*A;
        A+=d[l]/ni[l+1]*v;
    }
    c[3]=(v+1./F)/(A*(1.-N2));d[3]=A*F+.1*z[6];
    double sa=ang[field*2],ca=ang[field*2+1],H=F*(sa/ca);
    double nu[4]={1./glass[k],glass[k],1./glass[k+3],glass[k+3]};
    double a[10]={}; // E,bar y,cross,bar v,v2,r1^2,r2^2,distortion,fail,unused
    if(j<N){
        const double*p=nodes+3*j;
        Ray r={6.25*p[0],6.25*p[1],0.,sa,ca};
        #pragma unroll
        for(int l=0;l<4;l++)if(!pass(r,c[l],d[l],nu[l],a[5+l/2])){a[8]=1.;break;}
        if(j==0&&field&&k==1)a[7]=fabs(r.y/H-1.);
        double x=r.x,y=r.y-H,w=p[2]/3.,s=r.l/r.n,t=r.m/r.n;
        a[0]=w*(x*x+y*y);a[1]=w*y;
        a[2]=w*(x*s+y*t);a[3]=w*t;a[4]=w*(s*s+t*t);
        if(!(isfinite(a[0])&&isfinite(a[4])))a[8]=1.;
    }
    __shared__ double h[4][10];
    #pragma unroll
    for(int c=0;c<10;c++){
        double y=c<5?addwarp(a[c]):maxwarp(a[c]);
        if(!lane)h[warp][c]=y;
    }
    __syncthreads();
    if(tid<10){
        double y=h[0][tid];
        for(int j=1;j<4;j++)y=tid<5?y+h[j][tid]:fmax(y,h[j][tid]);
        out[tid]=y;
    }
}
extern "C" __global__ void reduce5(const double *zz,const double *g,const double*buf,
        int batch,int chunks,double*dest,double eps){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=batch)return;
    const double*z=zz+idx*9,*glass=g+idx*6;
    buf+=idx*9*chunks*10;
    double*out=dest+idx*20;int M=0;
    // Insert the optical model's original paraxial and constraint code.
    const bool front=true,back=false,bond=false;
    int slot=0,cut=0;
    double*info=nullptr;
    /*GAUSSIAN*/
    double E=0.,L=0.,R=0.;
    bool failed=false;
    for(int fi=0;fi<3;fi++){
        double s[5]={},dist=0.;
        for(int i=0;i<3*chunks;i++){
            const double *p=buf+(fi*3*chunks+i)*10;
            #pragma unroll
            for(int j=0;j<5;j++)s[j]+=p[j];
            r[0]=fmax(r[0],p[5]);r[2]=fmax(r[2],p[6]);
            dist=fmax(dist,p[7]);failed=failed||p[8]>0.;
        }
        E+=s[0]-s[1]*s[1];L+=s[2]-s[1]*s[3];R+=s[4]-s[3]*s[3];
        if(fi)out[fi-1]=dist-.005+eps*.0001;
    }
    if(failed||!(E>=0.&&R>0.))return;
    /*CHECKS*/
    out[17]=E;out[18]=L;out[19]=R;
}
