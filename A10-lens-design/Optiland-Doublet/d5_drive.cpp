// Portable small-case reference for the GPU catalogue sampler.
#include "d5_quartic.h"
#define __global__
namespace {
struct Coord{int x;};
constexpr Coord blockIdx{0},blockDim{1};
thread_local Coord threadIdx;
inline int atomicAdd(int* x,int v){int n=*x;*x+=v;return n;}
}
#include "d5_propose.cu"
#undef __global__
extern "C" void generate_cpu(const double*G,const int *ix,int count,int base,int epoch,int seed,int M,
     double *X,int *I,int *slot,double *meta,int *stats,int *size,int stopmode){
    for(int t=0;t<count;t++){
        threadIdx.x=t;
        propose(G,ix,count,base,epoch,seed,M,X,I,slot,meta,stats,size,stopmode);
    }
}
