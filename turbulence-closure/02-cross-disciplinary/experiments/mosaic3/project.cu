// Input is the vorticity spectrum. The constant mode carries both mean velocities.
extern "C" __global__ void momentum(int p,int s,const int *src,const float2 *features,
                                   const Z *phase,const Z *state,Z *work) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p)return;
    int j=src[i];
    Z a=z(),b=z();
    if(!i){
        a=z(state[0].x);
        b=z(state[0].y);
    }else if(j>=0){
        Z v=turn(state[j],phase[j],s);
        v=z(-v.y,v.x);
        const float2 f=features[i];
        a=mul(f.x,v);
        b=mul(f.y,v);
    }
    work[i]=a;
    work[i+p]=b;
}

extern "C" __global__ void deviator(int n,float *field){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float u=field[i],v=field[n+i];
    field[i]=(v-u)*(v+u);
    field[n+i]=u*v;
}

__device__ inline Z project(const Z *t,int j,int stride,float2 screen,Z phase,int s) {
    // screen = (kx ky, kx^2 - ky^2) * outgoing filter / (M*M).
    return turn(acc(screen.x,t[j],mul(screen.y,t[stride+j])),phase,s);
}
