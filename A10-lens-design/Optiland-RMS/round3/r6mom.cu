// Fixed physical lengths vs fixed surface powers. Both keep the marginal
// axial height at every interface. Meet at the real E3 rear aperture.
#define RMK extern "C" __global__
#define RMF __device__ __forceinline__
#define RMD __device__ __noinline__
struct RMRow{ double f[8],cost,change,valid,P,shape,steps; };
static_assert(sizeof(RMRow)==14*sizeof(double),"row");
RMF double rmsq(double v){return v*v;}
RMF double rmsag(double c,double r){return c*r*r/(1.+sqrt(fmax(0.,1.-rmsq(c*r))));}
RMF void rmcoeff(const double *z,OMPencil&a,int k){
    const double*q=z+24+3*(k/2);double c=.01*z[k]/(k&1?1.-q[1]:q[1]-1.);
    if(k&1)a.refract(c,1.,0.,0.);
    else a.refract(c,q[1],q[0]-q[1],q[2]-q[1]);
}
RMD void rmchange(const double*base,double*z,const double*glass,const int*rows,
                  int first,int code,int width,int run,int start,int&changed){
    double h=1.,p=0.;
    #pragma unroll 1
    for(int k=0;k<6;k++){
        int i=2*k;
        double n=base[25+3*k];
        double x=p-.01*base[i]*h,b=base[12+i];
        double y=h+x*b,v=x-.01*base[i+1]*y;
        if(k>=first&&k<first+3){
            int l=code%width;code/=width;
            int rank=l?l+start:0;
            int id=rows[k*64+rank];
            const double*q=glass+3*id;
            bool different=false;
            for(int j=0;j<3;j++){
                different|=q[j]!=base[24+3*k+j];
                z[24+3*k+j]=q[j];
            }
            changed+=int(different);z[42+k]=id;
            if(run){
                double w=x*q[1]/n;
                z[i]=100.*(p-w)/h;z[i+1]=100.*(w-v)/y;
                z[12+i]=b*n/q[1];
            }
        }
        if(k!=5)h=y+base[13+i]*v;
        p=v;
    }
}
RMD OMPencil rmproject(const double*z,int part,double*axes){
    OMPencil a={1.,0.,0.,1.,1.,0.,0.,{}};
    for(int k=0;k<12;k++){
        if(axes)axes[k]=a.h;
        rmcoeff(z,a,k);
        if(k==5)a.centre();
        a.advance(k==11?-a.h/a.p:z[12+k]);
        if(k==5&&part==1)a.m=OMMoments{};
        if(k==5&&part==0)break;
    }
    return a;
}
RMF void rmfeat(const double*z,int part,double*dst,double&petz){
    auto a=rmproject(z,part,nullptr);
    double f=49.50000000009997,r=f/(2.*4.079999999989998);
    const int fields[]={0,7,10,12,14};
    double m2=0.,m4=0.;
    for(int k=0;k<5;k++){
        double q=rmsq(sin(.017453292519943295*fields[k]));
        m2+=q/5.;m4+=q*q/5.;
    }
    a.m.features(f,r,m2,m4,dst);
    petz=a.m.P;
}
RMD double rmpenalty(const double*state,const double*z,int part,double&movement){
    double cost=0.;movement=0.;
    for(int k=part*3;k<part*3+3;k++){
        double n=z[25+3*k];
        double a=.01*z[2*k]/(n-1.),d=.01*z[2*k+1]/(1.-n);
        double r=fmax(state[42+2*k],state[43+2*k]);
        if(!(fabs(a)*r<1.16&&fabs(d)*r<1.16))return 1.e70;
        double ct=n*z[12+2*k];
        double et=ct+rmsag(d,r)-rmsag(a,r);
        cost+=rmsq(fmin(0.,ct-2.))+rmsq(fmin(0.,et-1.));
        cost+=rmsq(12.*fmin(0.,1.-r*fabs(a)))+rmsq(12.*fmin(0.,1.-r*fabs(d)));
        if(k<part*3+2){
            double r2=fmin(r,fmax(state[44+2*k],state[45+2*k]));
            double c2=.01*z[2*k+2]/(z[28+3*k]-1.);
            cost+=rmsq(fmin(0.,z[13+2*k]+rmsag(c2,r2)-rmsag(d,r2)));
        }
        movement+=rmsq(a-state[2*k])+rmsq(d-state[2*k+1]);
    }
    return cost;
}
RMK void rmbank(const double*state,const double*base,const double*catalog,const int*ids,
              long long dim,long long start,long long n,RMRow*lattice){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    int part=blockIdx.y%2,arm=blockIdx.y/2;
    double z[64];for(int j=0;j<64;j++)z[j]=base[j];
    int changed=0;
    rmchange(base,z,catalog,ids,part*3,k,dim,arm,start,changed);
    RMRow&v=lattice[blockIdx.y*n+k];
    double ref[8],w;
    rmfeat(base,part,ref,w);rmfeat(z,part,v.f,v.P);
    for(int j=0;j<8;j++)v.f[j]-=ref[j];
    v.cost=rmpenalty(state,z,part,v.shape);
    v.P-=w;
    v.valid=v.cost<1.e60;
    v.change=changed;
    v.steps=k;
}
RMF void rmmin(double&x,int&y){
    __shared__ double q[128];__shared__ int p[128];
    int k=threadIdx.x;
    q[k]=x;p[k]=y;__syncthreads();
    for(int d=64;d;d/=2){
       if(k<d&&(q[k+d]<q[k]||(q[k+d]==q[k]&&p[k+d]<p[k]))){q[k]=q[k+d];p[k]=p[k+d];}
       __syncthreads();
    }
    x=q[0];y=p[0];__syncthreads();
}
// In each residue class of the rear triple keep the best complementary
// front. The second pass uses its own residue of front rows for diversity.
RMK void rmjoin(const RMRow*rows,long long start,long long n,long long strata,
             long long changes,double shape,double penalty,double match,double*out){
    int a=blockIdx.x+start,arm=blockIdx.z,r=blockIdx.y,t=threadIdx.x;
    if(a>=n)return;
    const RMRow*l=rows+arm*2*n;
    const RMRow A=l[a];
    double val=1.e70;int k=-1;
    if(A.valid){
      for(int j=r+t*strata;j<n;j+=128*strata){
         const RMRow B=l[n+j];
         if(!B.valid||A.change+B.change<changes)continue;
         double cost=(A.cost+B.cost)*penalty+(A.shape+B.shape)*shape;
         for(int i=0;i<8;i++)cost+=rmsq(A.f[i]+B.f[i]);
         cost+=match*rmsq(A.P+B.P);
         if(cost<val){val=cost;k=j;}
      }
    }
    rmmin(val,k);
    if(!t){int idx=((arm*n+a)*strata+r)*2;out[idx]=val;out[idx+1]=k;}
}
RMK void rmbest(const double*base,const double*cat,const int*ids,const RMRow*rows,const double*pairs,
       long long n,long long width,long long skip,long long count,long long strata,long long salt,
       double*states,double*record,int*bad){
    int k=blockIdx.x,arm=blockIdx.y,t=threadIdx.x,r=k%strata,blocks=count/strata;
    double best=1.e66;int row=-1;
    for(int j=t;j<n;j+=128){
        if(((j+17*r+salt)%blocks)!=k/strata)continue;
        double v=pairs[((arm*n+j)*strata+r)*2];
        if(v<best){best=v;row=j;}
    }
    rmmin(best,row);
    if(t)return;
    if(row<0){atomicAdd(bad,1);return;}
    int b=int(pairs[((arm*n+row)*strata+r)*2+1]);
    int index=k*2+arm;
    double*z=states+index*64,*stats=record+index*20;
    for(int i=0;i<64;i++)z[i]=base[i];
    int moves=0;rmchange(base,z,cat,ids,0,row,width,arm,skip,moves);
    rmchange(base,z,cat,ids,3,b,width,arm,skip,moves);
    z[50]=(k+1)+(k/15);z[51]=arm;z[52]=moves;
    double x[8],P;rmfeat(z,2,x,P);
    double u[8],P0;rmfeat(base,2,u,P0);
    double aa[12],bb[12];
    auto a=rmproject(z,2,aa),a0=rmproject(base,2,bb);
    double err=0.,axis=0.;
    double sq=0.;const auto&F=rows[2*n*arm+row];const auto&R=rows[2*n*arm+n+b];
    for(int j=0;j<8;j++){
        double m=F.f[j]+R.f[j];
        sq+=m*m;err=fmax(err,fabs(x[j]-u[j]-m));
        stats[12+j]=m;
    }
    for(int i=0;i<12;i++)axis=fmax(axis,fabs(aa[i]-bb[i]));
    double tidal=fabs(a.m.D-.5*a.m.E-a.m.P);
    stats[0]=row;stats[1]=b;stats[2]=best;stats[3]=sq;
    stats[4]=F.cost+R.cost;stats[5]=F.shape+R.shape;stats[6]=moves;
    stats[7]=err;stats[8]=axis;stats[9]=tidal;
    stats[10]=fabs(a.determinant()-1.);stats[11]=fabs(a.p-a0.p);
    z[53]=axis;
    if(!(err<1.e-7&&axis<1.e-10&&tidal<1.e-10&&isfinite(best)&&stats[10]<1.e-11))atomicAdd(bad,1);
}
