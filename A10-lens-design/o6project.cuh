// Orthogonal components of the actual sampled spot residual. Shape: field,
// F/d/C, pupil, x/y. The supplied residual already contains sqrt(weight).
// No expansion in field or aperture, no third-order approximation.
constexpr int O6PD=16;
struct O6PW{double core,shape,primary,secondary;};
template<int NF> __device__ __noinline__ bool o6Project(double*Y,const double*nodes,int n,
                   O6PW amp,double*record){
    static_assert(NF==3||NF==5,"unknown field schedule");
    double x[NF][3],y[NF][3],mean[NF]={},t[NF]={};
    double xx=0.,yy=0.;
    for(int i=0;i<n;i++){
        double a=nodes[3*i],b=nodes[3*i+1],w=nodes[3*i+2];
        xx+=w*a*a;yy+=w*b*b;
    }
    if(!(xx>1.e-10&&yy>1.e-10))return false;
    const double G=2.25/xx+.25/yy,g0=.25/xx+.25/yy;
    double energy=0.,t1=0.,t2=0.,p1=0.,p2=0.,tp=0.;
    #pragma unroll 1
    for(int j=0;j<NF;j++){
       double angle=NF==3?1.5*j:j==0?0.:j==1?7.:j==2?10.:j==3?12.:14.;
       double s=sin(angle*.017453292519943295);
       t[j]=s*s;t1+=s*s;t2+=t[j]*t[j];
       for(int k=0;k<3;k++){
          const double*v=Y+2*n*(3*j+k);
          double a=0.,b=0.;
          for(int i=0;i<n;i++){
             double w=sqrt(nodes[3*i+2]);
             a+=v[2*i]*nodes[3*i]*w;b+=v[2*i+1]*nodes[3*i+1]*w;
             if(record)energy+=v[2*i]*v[2*i]+v[2*i+1]*v[2*i+1];
          }
          x[j][k]=a/xx;y[j][k]=b/yy;
          mean[j]+=j?(1.5*x[j][k]-.5*y[j][k])/3.:(x[j][k]+y[j][k])/6.;
       }
       if(j){
          mean[j]-=mean[0];
          p1+=mean[j];p2+=mean[j]*mean[j];tp+=t[j]*mean[j];
       }
    }
    double beta=g0/(G+(NF-1)*g0);
    double tt=t2-beta*t1*t1;
    if(!(tt>1.e-18))return false;
    double coef=(tp-beta*t1*p1)/tt;
    double common=3.*(p2-beta*p1*p1)/G,primary=3.*coef*coef*tt/G;
    double shape=common-primary;
    double mu[NF]={};
    for(int j=1;j<NF;j++){
        double b=(mean[j]-beta*p1)/G,a=coef*(t[j]-beta*t1)/G;
        mu[j]=(amp.core-1.)*a+(amp.shape-1.)*(b-a);mu[0]-=mu[j];
    }
    double f0=0.,f1=0.,newmass=0.,largest=0.,worst=0.;
    #pragma unroll 1
    for(int j=0;j<NF;j++){
        double af=.5*(x[j][0]-y[j][0]),ad=.5*(x[j][1]-y[j][1]),ac=.5*(x[j][2]-y[j][2]);
        double red=af-ac,blue=af-2.*ad+ac;
        f0+=red*red/(2.*g0);f1+=blue*blue/(6.*g0);
        if(fabs(red)>fabs(largest))largest=red;
        if(fabs(blue)>fabs(worst))worst=blue;
        for(int k=0;k<3;k++){
           double tint=(amp.primary-1.)*red*(1.-k)/(2.*g0)+
                  (amp.secondary-1.)*blue*(k==1?-2.:1.)/(6.*g0);
           double v=((j?1.5:.5)*mu[j]+.5*tint)/xx;
           double u=((j?-.5:.5)*mu[j]-.5*tint)/yy;
           double*r=Y+2*n*(3*j+k);
           for(int i=0;i<n;i++){
               double a=sqrt(nodes[3*i+2]);
               r[2*i]+=a*nodes[3*i]*v;r[2*i+1]+=a*nodes[3*i+1]*u;
               if(record)newmass+=r[2*i]*r[2*i]+r[2*i+1]*r[2*i+1];
           }
        }
    }
    if(record){
        double rest=energy-common-f0-f1;
        double expected=rest+primary*amp.core*amp.core+shape*amp.shape*amp.shape
                     +f0*amp.primary*amp.primary+f1*amp.secondary*amp.secondary;
        record[0]=energy;record[1]=primary;record[2]=shape;record[3]=f0;record[4]=f1;record[5]=rest;
        record[6]=newmass;record[7]=expected;record[8]=fabs(newmass-expected);
        record[9]=xx;record[10]=yy;record[11]=coef;record[12]=mean[NF-1];
        record[13]=largest;record[14]=worst;record[15]=common;
        if(!(rest>=-1.e-11*(1.+energy)&&fabs(newmass-expected)<3.e-11*(1.+energy+newmass)))return false;
    }
    return true;
}
extern "C" __global__ void o6Modes(double*x,const double*nodes,long long n,long long count,long long fields,
         const double*weight,long long stride,double*report,int*failed){
    int b=threadIdx.x+blockDim.x*blockIdx.x;
    if(b>=count)return;
    const double*w=weight+4*(stride?b/stride:0);
    O6PW c={w[0],w[1],w[2],w[3]};
    double*s=x+(long long)b*fields*6*n;
    double*r=report?report+b*O6PD:nullptr;
    bool pass=false;
    if(fields==3)pass=o6Project<3>(s,nodes,n,c,r);
    if(fields==5)pass=o6Project<5>(s,nodes,n,c,r);
    if(!pass)atomicAdd(failed,1);
}
