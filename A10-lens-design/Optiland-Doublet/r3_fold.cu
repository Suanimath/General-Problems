// 1, 2 or 4 warps evaluate one tile of the actual quadrature. For a
// reflected pair use the difference in x and the mean in y. A self-pair
// only retains y. The tiny floating errors in node symmetry are enclosed
// as intervals, never rounded away.
extern "C" __global__ void foldImage(const double*table,const double*glass,const int*pairs,int N,
        const double*prefix,const double*ang,const double*nodes,int nr,const double*box,
        const int*code,double*tmp,int*fault,double relax){
    int j=blockIdx.x,tid=threadIdx.x,tile=blockIdx.y,block=j*gridDim.y+tile;
    if(j>=N||code[j])return;
    Rear r;const double*t=box+10*j;
    int a=r.init(table,glass,pairs+2*j,t,false);
    if(!a)a=r.propagate(1);
    if(a){if(!tid)fault[block]=a;return;}
    AxisBox f;f.init(r);
    I sums[29];
    int invalid=0;
    for(int i=tid+tile*blockDim.x;i<3*nr;i+=blockDim.x*gridDim.y){
        const double*node=nodes+6*(i%nr);
        int k=i/nr;Incident v;SkewRay ray;
        if(!v.init(prefix,glass,pairs[2*j],k,node,ang)){invalid=-27;continue;}
        int ok=ray.compute(r,f,k,v);
        if(ok!=1){
            if(ok<0)invalid=-28;
            if(ok==2&&invalid>=0)invalid=28;
            continue;
        }
        double p=node[4];
        double base=fmax(1.e-23,r.h.b*relax);
        double err=fmax(node[5]?hiabs(ray.row[0].err):0.,hiabs(ray.row[1].err));
        double ratio=err/base;
        I w(fmin(p,p/(1.+ratio*ratio)));
        if(!(w.a>0.))continue;
        sums[28]=sums[28]+w;
        for(int h=node[5]?0:1;h<2;h++){
            Row z=ray.row[h];
            sums[21]=sums[21]+w*sq(z.err);
            for(int k=0;k<6;k++){
                I b=w*z.col[k];
                if(h)sums[22+k]=sums[22+k]+b;
                for(int l=0;l<=k;l++){
                    int n=symindex(k,l);
                    sums[n]=sums[n]+b*z.col[l];
                }
            }
        }
    }
    __shared__ double buf[4][58];
    int bad=__syncthreads_count(invalid<0);
    int reject=__syncthreads_count(invalid>0);
    if(!tid)fault[block]=bad?-29:(reject?29:0);
    if(bad||reject)return;
    int lane=tid%32,warp=tid/32;
    for(int i=0;i<29;i++){
        I k=warp_accum(sums[i]);
        if(!lane)storeI(buf[warp]+2*i,k);
    }
    __syncthreads();
    if(tid<29){
        I v=loadI(buf[0]+2*tid);
        for(int k=1;k<blockDim.x/32;k++)v=v+loadI(buf[k]+2*tid);
        storeI(tmp+block*58+2*tid,v);
    }
}
extern "C" __global__ void foldAccum(int N,int tiles,int*code,double*values,const double*tmp,const int*fault){
    int j=blockIdx.x,tid=threadIdx.x;
    if(j>=N||code[j])return;
    int bad=0;
    for(int k=j*tiles;k<(j+1)*tiles;k++)if(fault[k])bad=fault[k];
    if(bad){if(!tid)code[j]=bad;return;}
    __shared__ double buf[58];
    if(tid<29){
        I v;
        for(int k=j*tiles;k<(j+1)*tiles;k++)v=v+loadI(tmp+k*58+2*tid);
        storeI(buf+2*tid,v);
    }
    __syncthreads();
    if(tid<22){
        I w=loadI(buf+56);
        if(!(w.a>0.))return;
        I v=loadI(buf+2*tid);
        if(tid<21){
            int k=0;
            while((k+1)*(k+2)/2<=tid)k++;
            int l=tid-k*(k+1)/2;
            v=v-loadI(buf+44+2*k)*loadI(buf+44+2*l)/w;
        }
        double* dest=values+44*j+2*tid;
        storeI(dest,v+loadI(dest));
    }
}

