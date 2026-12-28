// Loss of the full fixed-contact Schur model, for all pairs of 1500 glasses.
// Count events even when predicted multipliers cease to be positive. The
// subsequent nonlinear trials are the only way such predictions are scored.
#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" void pairs(int n,int m,int cols,int end_multiplier,int m1,int m2,const double* a,const double* b,
                      const double* ref,double* loss,double* risk,uint8_t* flag){
  for(int row=0; row<n; ++row){
    const double* x=a+row*cols;
    for(int i=0;i<m;++i){
      const double* y=b+i*cols;
      const int t=row*m+i;
      loss[t]=x[0]+y[0]+x[1]*y[1]+x[2]*y[2]+x[3]*y[3];
      double r=0;
      for(int k=4;k<4+25;++k)r=std::max(r,std::abs(x[k]+y[k]));
      risk[t]=r;
      unsigned mask=0;
      for(int k=4+25;k<end_multiplier;++k)
        if(x[k]+y[k]+ref[k]<0){mask|=1;break;}
      for(int k=end_multiplier;k<m1;++k)
        if(x[k]+y[k]+ref[k]<0){mask|=2;break;}
      for(int k=m1;k<m2;++k)
        if(x[k]+y[k]+ref[k]<0){mask|=4;break;}
      flag[t]=mask;
    }
  }
}

