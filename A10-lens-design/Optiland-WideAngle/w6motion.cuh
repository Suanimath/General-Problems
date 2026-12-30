KERNEL void prefer(Lens*state,const Lens*best,const Quality*q){
  int b=blockIdx.x;if(feasible(q[b]))state[b]=best[b];
}
