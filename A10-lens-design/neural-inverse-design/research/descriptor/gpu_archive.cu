// Archive validation only. Append to the same independent unit-ray source
// as gpu_verify. Each design has a distinct error flag and stop radius.
extern "C" __global__ void arch_reference(const double *bank,int B,int banks,double *R,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B)return;
    Ray r;
    int rc=run(bank+38*i*banks,0.,1.,r,true);
    if(rc){atomicMax(err+i,rc);return;}
    if(!(r.stop2>0.)){atomicMax(err+i,121);return;}
    R[i]=r.stop2;
}
extern "C" __global__ void arch_grid(const double *bank,int B,int banks,const double *points,int N,
          int physical,const double *R,double *vals,double *cover,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=i/N,h=j/banks;
    if(h>=B)return;
    const double *a=bank+38*j;
    const double *u=points+2*(i%N);
    Ray r;
    double f=1.,x=u[0],y=u[1];
    int rc=0,tries=0;
    double *p=vals+5*i;
    if(physical){
        Ray axis;
        rc=run(a,0.,0.,axis,true);
        if(!rc){
            double t=sqrt(R[h]),tx=t*x,ty=t*y;
            rc=aim_one(a,tx,ty,axis,x,y,r,tries);
            if(!rc){
                if(!(jac_stop(r)>0.&&err_stop(r,tx,ty)<1.e-10))rc=120;
                else f=R[h]/jac_stop(r);
            }
        }
    }else rc=run(a,x,y,r);
    p[4]=double(tries);
    if(rc){atomicMax(err+h,rc);return;}
    if(!(isfinite(r.x.v)&&isfinite(r.y.v)&&isfinite(f)&&f>0.)){atomicMax(err+h,122);return;}
    p[0]=r.x.v;p[1]=r.y.v;p[2]=f;p[3]=r.forward;
    for(int k=0;k<11;k++)cover[11*i+k]=r.cover[k];
}

