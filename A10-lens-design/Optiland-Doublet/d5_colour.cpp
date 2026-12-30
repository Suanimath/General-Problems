#include "d4_native.cpp"
#include "d5_colour.h"
extern "C" int coloured(const double*z,const double*G,const double*P,int n,int slot,
                          double e,double amin,double *out,double*info,int fixed,const double* factors){
    std::vector<double> buf(18*n);
    int s=d4::trace(z,G,P,n,slot,e,amin,out,info,buf.data(),fixed!=0);
    if(s!=1)return s;
    return d5colour(out,buf.data(),P,n,factors[0],factors[1],factors[2],factors[3])?1:-71;
}
