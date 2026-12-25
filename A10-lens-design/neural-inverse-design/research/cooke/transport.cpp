// C19. Batched fields with true stop aiming and optional first variations.
#include <vector>
#include <algorithm>
#define STORE_IMAGE_JACOBIAN
#include "stop.cpp"
extern "C" int shape5(const double*,const double*,const double*,double,
                      const double*,int,int,double*,double*);
extern "C" int transport(const double*x,const double*params,const double*c,const double*t,
       const double*n,double aperture,const double*fields,int nf,const double*uv,int nr,
       double*batch,double*jac,double*meta){
    if(nr<=0||nf<=0||nf>2048||nr>65536)return -1;
    std::vector<double> entrance(2*nr);
    for(int j=0;j<nf;j++){
        double* out=batch+26*j*nr;
        physical26(c,t,n,fields[j],aperture,uv,nr,out);
        for(int k=0;k<nr;k++){
            if(out[k*26]!=0.)return int(out[k*26]);
            std::copy(out+k*26+7,out+k*26+9,entrance.data()+2*k);
        }
        if(jac){
            const int code=shape5(x,params,n,fields[j],entrance.data(),nr,1,jac+24*j*nr,meta);
            if(code)return 10+code;
        }
    }
    return 0;
}
