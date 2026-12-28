// Portability test only. Identical per-candidate operations to the CUDA implementation.
#include <cmath>
#include <algorithm>
using namespace std;
#define __global__
#define __device__
struct u {int x;};
static u blockIdx={0},threadIdx={0},blockDim={1};
#include "r2_gen.cu"
extern "C" void batch(const double* spec,const int* pairs,const double* random,int B,
    int count,long long offset,int style,int force,double* z,int*s,double*cost,double*abc){
    for(int j=0;j<B;j++){
        blockIdx.x=j;
        generate(spec,pairs,random,B,count,offset,style,force,z,s,cost,abc);
    }
}
