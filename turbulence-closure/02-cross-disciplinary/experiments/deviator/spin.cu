// Two forward transforms. Signed polynomial symbols live in bounds/stress.py.
// Rows are physical, so conjugation is simply the sign of the imaginary part.
extern "C" __global__ void products(
        int B,int N,int R,int F,const double *v,const double*,const double*,double *out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*R)return;
    int b=i/R,p=i%R;
    const double *s=v+b*F*R+p;
    Z a={s[0],s[R]},t;
    if(F==2) {
        t=mul(a,a);
    } else if(F==6) {
        Z y={s[2*R],s[3*R]},h={s[4*R],s[5*R]};
        Z w=add(a,y);
        t=add(mul(a,a),add(mul(y,w),mul(h,conjz(w))));
    } else {
        Z y={s[2*R],s[3*R]},q={s[4*R],s[5*R]},h={s[6*R],s[7*R]};
        t=add(add(times(y,a.x),times(q,a.y)),
              mul(h,conjz(add(times(y,.5),times(q,1./3.)))));
    }
    out[2*b*R+p]=t.x;
    out[(2*b+1)*R+p]=.5*t.y;
}

__device__ inline Z assemble(int code,int j,int b,int P,int off,const Z *spectrum){
    int xi=j%(NGRID/2+1),yi=j/(NGRID/2+1);
    if(yi>NGRID/2)yi-=NGRID;
    double x=xi,y=yi;
    const Z *s=spectrum+b*2*P+off;
    return add(times(s[0],x*y),times(s[P],y*y-x*x));
}
