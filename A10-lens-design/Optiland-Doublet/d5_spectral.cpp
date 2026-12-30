// Physical one-wavelength moment transfer in a d-line frame. The detector
// and the reference direction can be arbitrary PROVIDED they are shared
// between all wavelengths. Every wavelength has its own aimed input rays.
#ifdef __CUDACC__
#define D5DEV __device__ __forceinline__
#else
#include <cmath>
#include <algorithm>
using namespace std;
#define D5DEV inline
#endif
D5DEV bool d5_mono(const double* frame,const double* params,const double* pupil,
                   int count,int slot,double* moments) {
    // p=1/(n_d-1), q=(n_lambda-n_d)/(n_d-1)
    const double a=params[0],b=params[2];
    const double n=1.+(1.+params[1])/a,m=1.+(1.+params[3])/b;
    const double media[5]={1.,n,1.,m,1.};
    const double dist[4]={frame[4]*(1.+1./a),frame[5],frame[6]*(1.+1./b),frame[7]};
    const double c[4]={a*frame[0],-a*frame[1],b*frame[2],-b*frame[3]};
    if((slot!=10&&slot!=0)||(slot==10&&c[0]<0.))return false;
    for(int field=0;field<3;field++){
        const double si=frame[9+2*field],co=frame[10+2*field];
        double ay=0.,ap=0.,A=0.,B=0.,C=0.;
        for(int j=0;j<count;j++){
            const double *node=pupil+3*j;
            const double wt=node[2];
            if(!wt)continue;
            double X=6.25*node[0],Y=6.25*node[1];
            if(slot==0){
                const double z=X*X+Y*Y,a0=1.-c[0]*c[0]*z;
                if(!(a0>0.))return false;
                Y-=si/co*c[0]*z/(1.+sqrt(a0));
            }
            double px=0.,py=si,w=co;
            for(int l=0;l<4;l++){
                const double k=c[l],rr=X*X+Y*Y,h=w-k*(X*px+Y*py);
                const double e=media[l],u=media[l+1];
                const double inc=h*h-e*e*k*k*rr;
                const double trans=inc+(u-e)*(u+e);
                if(!(inc>0.&&trans>0.&&h>0.))return false;
                const double z=k*rr/(h+sqrt(inc));
                const double dz=z*w;
                X+=z*px;Y+=z*py;
                const double q=(u-e)*(u+e)/(sqrt(inc)+sqrt(trans));
                px-=q*k*X;py-=q*k*Y;w+=q*(1.-k*dz);
                if(!(w>0.&&1.-k*dz>0.))return false;
                const double advance=(dist[l]-dz)/w;
                X+=advance*px;Y+=advance*py;
            }
            Y-=si*frame[8];
            px/=w;py=py/w-si*frame[15];
            ay+=wt*Y;ap+=wt*py;
            A+=wt*(X*X+Y*Y);B+=wt*(X*px+Y*py);C+=wt*(px*px+py*py);
        }
        moments[field*5]=ay;moments[field*5+1]=ap;
        moments[field*5+2]=A;moments[field*5+3]=B;moments[field*5+4]=C;
    }
    return true;
}
#ifdef __CUDACC__
extern "C" __global__ void d5_moments(const double* f,const double* pars,
                         const double* pts,int np,int slot,int ns,double* out,int* flags){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<ns)flags[j]=(int)d5_mono(f,pars+4*j,pts,np,slot,out+15*j);
}
#else
extern "C" void d5_moments(const double* f,const double* pars,const double* pts,
                       int np,int slot,int ns,double* out,int* flags){
    for(int j=0;j<ns;j++)flags[j]=(int)d5_mono(f,pars+4*j,pts,np,slot,out+15*j);
}
#endif

