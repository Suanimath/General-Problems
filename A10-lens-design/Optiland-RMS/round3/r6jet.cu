// Local residual interaction of non-paraxial front and rear changes,
// including their geometry warm starts. All downstream states use the
// real stop at surface 5. The only modal approximation is in the mixed
// difference. Differentiated real rays still determine the 23D projection.
using RJ=long long;
constexpr int RJM=1080,RJP=23,RJQ=28,RJD=12;
#define RJG extern "C" __global__
#define RJDV __device__ __forceinline__
RJDV int rjact(int i){return i==0?12:i==1?2:i==2?16:i==3?21:11;}
RJG void rjhalf(double*z,const double*d,const double*stats,RJ n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n)return;
    double*x=z+i*64;
    if(stats[6*i]<0.)x[48]=-1.;
    for(int k=0;k<RJP;k++)x[k+1]+=(k>=11&&k<22?3.:1.)*d[i*RJP+k];
}
// Powers and reduced propagation form an affine chart. The change in
// each half may also change the other half's geometry through the KKT.
RJG void rjwhole(const double*base,const double*half,const double*table,
           RJ n,RJ strata,RJ off,RJ size,double*states,int*index){
    int b=threadIdx.x+blockIdx.x*blockDim.x;if(b>=size)return;
    int t=off+b,a=t/strata,shape=a/n,front=2*n*shape+a%n;
    int k=int(table[2*t+1]),rear=(2*shape+1)*n+(k<0?0:k);
    double*x=states+64*b;
    for(int i=0;i<64;i++)x[i]=base[i];
    index[2*b]=front;index[2*b+1]=rear;
    if(k<0||table[2*t]>=1.e60){x[48]=-1.;x[51]=2.;return;}
    const double*p=half+64*front,*q=half+64*rear;
    for(int i=0;i<24;i++)x[i]=p[i]+q[i]-base[i];
    for(int i=0;i<18;i++)x[i+24]=(i<9?p:q)[i+24];
    for(int i=0;i<6;i++)x[i+42]=(i<3?p:q)[i+42];
    x[52]=p[52]+q[52];x[51]=2.;
}
RJG void rjmap(const double*V,RJ n,O6V*map,int*bad){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n*3)return;
    int b=i/3,w=i%3;
    const double*v=V+47*b;
    double A=1.,B=0.,C=0.,D=1.;
    for(int j=0;j<5;j++){
        double m=v[24+3*(j/2)+w];
        double f=(m-1.)*v[j]*(j%2?-1.:1.);
        double h=v[12+j]/(j%2?1.:m);
        C-=A*f;D-=B*f;A+=C*h;B+=D*h;
    }
    if(!(fabs(A)>.02&&v[42]>.02)){atomicExch(bad+b,1);map[i]={};return;}
    O6Jet q;q.start(v[42],A,B);
    O6V U,aim={};
    double old=1.;
    #pragma unroll 1
    for(int j=0;j<12;j++){
         double m=j%2?1.:v[24+3*(j/2)+w];
         O6V hit=q.refract(v[j],old,m,U);
         if(j==5)aim=hit;
         q.y=q.y+U*v[12+j];
         old=m;
    }
    map[i]=q.y.repair(aim,v[42]);
    if(!isfinite(map[i].p.qq+map[i].s.rq+map[i].p.r))atomicExch(bad+b,1);
}
RJG void rjplane(const O6V*map,const double*pupil,RJ n,RJ N,double*third,double*fifth){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n*15*N)return;
    int b=i/(15*N),j=i%N,w=(i/N)%3,f=(i/N/3)%5;
    int fields[5]={0,7,10,12,14};
    double s=sin(.017453292519943295*fields[f]);
    const O6V&q=map[3*b+w];
    int l=2*i+12*b;
    q.third().at(pupil[3*j],pupil[3*j+1],s,third[l],third[l+1]);
    q.at(pupil[3*j],pupil[3*j+1],s,fifth[l],fifth[l+1]);
}
RJDV double rjsum(double x){
    __shared__ double a[4];
    for(int j=16;j;j/=2)x+=__shfl_xor_sync(0xffffffff,x,j);
    if(!(threadIdx.x%32))a[threadIdx.x/32]=x;
    __syncthreads();
    x=(threadIdx.x%32<4)?a[threadIdx.x%32]:0.;
    __syncthreads();
    for(int j=16;j;j/=2)x+=__shfl_xor_sync(0xffffffff,x,j);
    return x;
}
RJDV double rjwarp(double x){
    for(int k=16;k;k/=2)x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
RJDV double rjdiff(const double*v,const double*h,const double*anchor,int l,int i,int j,int k){
    return v[RJM*l+k]+anchor[k]-h[RJM*i+k]-h[RJM*j+k];
}
// The direct residual is held out of arms 0,1,2 except for the accuracy
// statistics. All predictors receive the same true combined clearances.
RJG void rjmodel(const double*reference,const double*W,const double*A,const double*inv,
          const double*half,const double*all,const int*bad0,const int*bad,
          const double*c,const int*index,RJ N0,RJ n,RJ off,double eta,double penalty,
          double trust,const double*stats,double*metrics,double*shift){
    int b=blockIdx.x,r=blockIdx.y,t=threadIdx.x,l=t%32,w=t/32;
    int i=index[2*b],j=index[2*b+1];
    double*o=metrics+((off+b)*4+r)*RJD;
    if(bad[b]||bad0[i]||bad0[j]){
        if(!t){o[0]=1.e68;o[1]=0.;}
        return;
    }
    __shared__ double rhs[RJQ],d[RJQ],Y[RJM];
    double err=0.,yy=0.,prior=stats[6*i+1]+stats[6*j+1];
    for(int k=t;k<RJM;k+=128){
        double mixed=rjdiff(all,half,reference,b,i,j,k);
        double delta=(r==3?mixed:r==0?0.:rjdiff(all+r*n*RJM,half+r*N0*RJM,reference+r*RJM,b,i,j,k));
        double y=r==3?all[b*RJM+k]:half[i*RJM+k]+half[j*RJM+k]-reference[k]+delta;
        Y[k]=y;
        err+=(mixed-delta)*(mixed-delta);
        yy+=y*y;
    }
    double error=rjsum(err),held=rjsum(yy);
    for(int h=w;h<RJP;h+=4){
        double q=0.;
        for(int k=l;k<RJM;k+=32)q-=Y[k]*W[(h+1)*RJM+k];
        q=rjwarp(q);
        if(!l)rhs[h]=q;
    }
    if(t<5)rhs[RJP+t]=c[40*b+rjact(t)];
    __syncthreads();
    if(t<RJQ){
       double v=0.;
       for(int k=0;k<RJQ;k++)v=fma(inv[t*RJQ+k],rhs[k],v);
       d[t]=v;
       if(t<RJP)shift[((off+b)*4+r)*RJP+t]=v;
    }
    __syncthreads();
    double v=0.,test=0.;
    for(int k=t;k<RJM;k+=128){
       double x=0.;for(int u=0;u<RJP;u++)x=fma(W[(u+1)*RJM+k],d[u],x);
       double z=x+Y[k];v+=z*z;
       z=x+all[b*RJM+k];test+=z*z;
    }
    v=rjsum(v);test=rjsum(test);
    if(t)return;
    double cost=0.,sl=1.e20,m=0.,hi=0.,norm=0.;
    for(int k=0;k<RJP;k++){norm+=d[k]*d[k];hi=fmax(hi,fabs(d[k]));}
    for(int k=0;k<40;k++){
       double x=c[b*40+k];
       for(int h=0;h<RJP;h++)x=fma(A[k*24+h+1],d[h],x);
       sl=fmin(sl,x);cost+=x<0.?x*x:0.;
       for(int h=0;h<5;h++)if(rjact(h)==k)m=fmax(m,fabs(x));
    }
    double val=v+eta*norm+penalty*cost+trust*prior;
    bool ok=isfinite(val+error+held+test)&&m<1.e-5;
    o[0]=ok?val:1.e68;o[1]=ok;
    if(!ok)return;
    o[2]=held;o[3]=error;o[4]=v;o[5]=test;o[6]=sl;o[7]=cost;o[8]=norm;o[9]=hi;o[10]=m;o[11]=prior;
}
RJG void rjchoose(const double*pool,const double*data,const double*steps,const double*table,
       RJ n,RJ strata,RJ count,RJ salt,RJ route0,RJ route1,double cap,
       double*out,double*records,int*bad){
    int k=blockIdx.x,arm=blockIdx.y,h=threadIdx.x;
    int m=arm?route1:route0;
    __shared__ double val[128];__shared__ int code[128];
    double best=1.e60;int q=-1;
    // Split chart 0/1 and rear stratum evenly between both lists.
    int slot=k%strata,chart=(k/strata)%2,part=k/(2*strata),parts=count/(2*strata);
    for(int i=h;i<n;i+=128){
       if((i+17*slot+salt)%parts!=part)continue;
       int t=(chart*n+i)*strata+slot;
       const double*p=data+RJD*(4*t+m);
       if(p[1]&&p[0]<best){best=p[0];q=t;}
    }
    val[h]=best;code[h]=q;__syncthreads();
    for(int i=64;i;i/=2){
       if(h<i&&val[h+i]<val[h]){val[h]=val[h+i];code[h]=code[h+i];}
       __syncthreads();
    }
    if(h)return;
    q=code[0];if(q<0){atomicAdd(bad,1);return;}
    int b=2*k+arm;
    double*z=out+b*64;
    const double*delta=steps+(4*q+m)*RJP;
    const double*diag=data+(4*q+m)*RJD;
    for(int j=0;j<64;j++)z[j]=pool[64*q+j];
    double amount=fmin(1.,cap/fmax(diag[9],1.e-14));
    for(int j=0;j<RJP;j++)z[j+1]+=(j>=11&&j<22?3.:1.)*delta[j]*amount;
    z[50]=k+1+(k/15);z[51]=arm;
    double*x=records+b*(4*RJD+6);
    x[0]=chart;x[1]=(q/strata)%n;x[2]=table[2*q+1];x[3]=z[52];x[4]=m;x[5]=amount;
    for(int i=0;i<4*RJD;i++)x[6+i]=data[4*q*RJD+i];
}
