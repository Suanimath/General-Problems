// All dynamic arrays are FP32/complex64. The zero mode stores the two mean velocities.
using Z = float2;

__device__ inline Z z(float x=0.f,float y=0.f){return make_float2(x,y);}
__device__ inline Z add(Z a,Z b){return z(a.x+b.x,a.y+b.y);}
__device__ inline Z sub(Z a,Z b){return z(a.x-b.x,a.y-b.y);}
__device__ inline Z mul(float c,Z a){return z(c*a.x,c*a.y);}
__device__ inline Z acc(float c,Z a,Z b){return z(fmaf(c,a.x,b.x),fmaf(c,a.y,b.y));}
__device__ inline Z rot(Z a){return z(-a.y,a.x);}

extern "C" __global__ void initial(int n,int u,const int *to_pad,const Z *v,
        Z *w,Z *c,Z *v1,Z *v2,Z *v3){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=u)return;
    int j=i/(n/2+1),k=i%(n/2+1);
    int h=j<n/2?j:j-n;
    float scale=1.f/(n*n);
    Z a=z();
    if(i==0)a=mul(scale,z(v[0].x,v[u].x));
    else if(to_pad[i]>=0)
        a=mul(scale,rot(sub(mul(h,v[u+i]),mul(k,v[i]))));
    w[i]=a;
    c[i]=v1[i]=v2[i]=v3[i]=z();
}

extern "C" __global__ void lift(int p,const int *src,const float4 *features,
        const Z *state,Z *work){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p)return;
    int j=src[i];
    Z a=z(),b=z(),c=z(),d=z();
    if(!i){
        a=z(state[0].x);
        b=z(state[0].y);
    } else if(j>=0){
        Z v=rot(state[j]);
        float4 f=features[i];
        a=mul(f.x,v);
        b=mul(f.y,v);
        c=mul(f.z,v);
        d=mul(f.w,v);
    }
    work[i]=a;
    work[i+p]=b;
    work[i+2*p]=c;
    work[i+3*p]=d;
}

extern "C" __global__ void advection(int r,const float *real,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<r)out[i]=-fmaf(real[i],real[i+2*r],real[i+r]*real[i+3*r]);
}

// mode -1 advances the four-step recursion. 0..3 are Lawson stages; 4..5 ETD2.
extern "C" __global__ void march(int u,int mode,int compensate,float h,
        float fx,float fy,const int *to_pad,const float *screen,const float4 *weight,
        const Z *nonlinear,Z *w,Z *v1,Z *v2,Z *v3,Z *carry,Z *tmp,Z *total,Z *first){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=u)return;
    const int j=to_pad[i];
    const float4 f=weight[i];
    const float e=1.f+f.x,r=f.y;
    if(!i){
        if(mode==0||mode==1)tmp[0]=mul(r,w[0]);
        else if(mode==2||mode==4)tmp[0]=mul(e,w[0]);
        else w[0]=mul(e,w[0]);
        return;
    }
    if(j<0){
        tmp[i]=z();
        return;
    }
    const Z a=w[i];
    const Z force=i==4?z(fx,fy):z();
    Z b=mul(screen[i],nonlinear[j]);
    Z d;
    if(mode<0){
        d=mul(e,acc((583.f/256.f)*h,b,v1[i]));
    } else if(mode==0 || mode==1){
        if(mode==0){
            first[i]=b;
            total[i]=mul(e,b);
        } else total[i]=acc(2.f*r,b,total[i]);
        tmp[i]=acc(.5f*h*(mode==0?r:1.f),b,acc(f.z/(1.f+r),force,mul(r,a)));
        return;
    } else if(mode==2){
        total[i]=acc(2.f*r,b,total[i]);
        tmp[i]=acc(h*r,b,acc(f.z,force,mul(e,a)));
        return;
    } else if(mode==3){
        d=mul(h/6.f,add(total[i],b));
        b=first[i];
    } else if(mode==4){
        first[i]=b;
        tmp[i]=acc(f.z,add(force,b),mul(e,a));
        return;
    } else {
        Z old=first[i];
        d=acc(f.w,sub(b,old),mul(f.z,old));
    }
    if(mode<=3){
        // Transposed form with increments: each state is consumed before replacement.
        v1[i]=acc(.125f,d,mul(e,acc((-707.f/256.f)*h,b,v2[i])));
        v2[i]=acc(.125f,d,mul(e,acc((517.f/256.f)*h,b,v3[i])));
        v3[i]=acc(-21.f/32.f,d,mul((-33.f/256.f)*h*e,b));
    }
    Z change=acc(f.x,a,acc(f.z,force,d));
    if(compensate){
        // Preserve single-precision residuals, do not compile with fast-math.
        Z y=sub(change,carry[i]);
        Z s=add(a,y);
        carry[i]=sub(sub(s,a),y);
        w[i]=s;
    }else w[i]=add(a,change);
}

extern "C" __global__ void velocity(int n,int u,int count,const Z *all,Z *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=u*count)return;
    int j=i%u,slot=i/u;
    int x=j/(n/2+1),y=j%(n/2+1);
    if(x>=n/2)x-=n;
    int q=x*x+y*y;
    int pos=slot*(2*u)+j;
    Z a=all[i];
    if(j){
        a=mul(1.f/q,rot(a));
        out[pos]=mul(y,a);
        out[pos+u]=mul(-x,a);
    }else{
        out[pos]=z(a.x);
        out[pos+u]=z(a.y);
    }
}
