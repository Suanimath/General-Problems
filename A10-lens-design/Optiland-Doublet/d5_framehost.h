// Reference run on a CPU with binary64, round-to-nearest, no contraction.
// Each rounded operation is widened by at least one representable step.
// On CUDA the default r3_box directed instructions are used instead.
#ifndef __CUDACC__
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <algorithm>
using std::isfinite;using std::fmax;using std::fmin;using std::sqrt;
#define __device__
#define __forceinline__ inline
static_assert(std::numeric_limits<double>::is_iec559&&sizeof(double)==8);
inline double d5next(double x,bool hi){
    if(!isfinite(x))return std::nextafter(x,hi?INFINITY:-INFINITY);
    if(x==0.)return hi?std::numeric_limits<double>::denorm_min():-std::numeric_limits<double>::denorm_min();
    uint64_t t;
    std::memcpy(&t,&x,8);t+=((x>0.)==hi)?uint64_t(1):uint64_t(-1);
    double r;std::memcpy(&r,&t,8);return r;
}
inline double __dadd_rd(double a,double b){return d5next(a+b,0);}
inline double __dadd_ru(double a,double b){return d5next(a+b,1);}
inline double __dsub_rd(double a,double b){return d5next(a-b,0);}
inline double __dsub_ru(double a,double b){return d5next(a-b,1);}
inline double __dmul_rd(double a,double b){return d5next(a*b,0);}
inline double __dmul_ru(double a,double b){return d5next(a*b,1);}
inline double __ddiv_rd(double a,double b){return d5next(a/b,0);}
inline double __ddiv_ru(double a,double b){return d5next(a/b,1);}
inline double __dsqrt_rd(double a){return d5next(sqrt(a),0);}
inline double __dsqrt_ru(double a){return d5next(sqrt(a),1);}
#endif

