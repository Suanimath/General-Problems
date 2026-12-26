// Cell centres are the phase origin. Phase values are for the positive shift.
using Z=float2;
__device__ inline Z z(float a=0.f,float b=0.f){return make_float2(a,b);}
__device__ inline Z add(Z a,Z b){return z(a.x+b.x,a.y+b.y);}
__device__ inline Z sub(Z a,Z b){return z(a.x-b.x,a.y-b.y);}
__device__ inline Z mul(float a,Z v){return z(a*v.x,a*v.y);}
__device__ inline Z acc(float a,Z v,Z b){return z(fmaf(a,v.x,b.x),fmaf(a,v.y,b.y));}
__device__ inline Z turn(Z a,Z b,int s){
    return z(fmaf(a.x,b.x,-s*a.y*b.y),fmaf(a.y,b.x,s*a.x*b.y));
}

extern "C" __global__ void shift_lift(int p,int s,const int *src,const float4 *features,
        const Z *phase,const Z *state,Z *work){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p)return;
    int j=src[i];
    Z a=z(),b=z(),c=z(),d=z();
    if(!i){
        a=z(state[0].x);
        b=z(state[0].y);
    }else if(j>=0){
        Z v=turn(state[j],phase[j],s);
        v=z(-v.y,v.x);
        float4 f=features[i];
        a=mul(f.x,v); b=mul(f.y,v); c=mul(f.z,v); d=mul(f.w,v);
    }
    work[i]=a;work[i+p]=b;work[i+2*p]=c;work[i+3*p]=d;
}

// Mode -1 advances by a single invocation of the history recurrence.
// Modes 0--3 are the four stages of the exact-linear-part RK4 starter.
extern "C" __global__ void update(int u,int mode,int s,int average,int store_both,
        float h,float fx,float fy,const int *idx,const Z *phase,const float *screen,
        const float4 *weight,const float *tap,const Z *raw0,const Z *raw1,Z *w,
        Z *carry,Z *v1,Z *v2,Z *v3,Z *v4,Z *tmp,Z *total,Z *first){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=u)return;
    int j=idx[i];
    const float4 f=weight[i];
    const float e=1.f+f.x,r=f.y;
    if(!i){
        if(mode==0||mode==1)tmp[0]=mul(r,w[0]);
        else if(mode==2)tmp[0]=mul(e,w[0]);
        else w[0]=mul(e,w[0]);
        return;
    }
    if(j<0){tmp[i]=z();return;}
    const Z a=w[i];
    const Z force=i==4?z(fx,fy):z();
    const Z rot=phase[i];
    const Z g=mul(screen[i],turn(raw0[j],rot,-s));
    Z b=g;
    if(average)b=mul(.5f,add(g,mul(screen[i],turn(raw1[j],rot,s))));
    Z d;
    if(mode<0){
        d=mul(e,acc(tap[0]*h,b,v1[i]));
    }else if(mode<2){
        if(!mode){
            first[i]=store_both?b:g;
            total[i]=mul(e,b);
        }else total[i]=acc(2.f*r,b,total[i]);
        tmp[i]=acc(.5f*h*(!mode?r:1.f),b,acc(f.z/(1.f+r),force,mul(r,a)));
        return;
    }else if(mode==2){
        total[i]=acc(2.f*r,b,total[i]);
        tmp[i]=acc(h*r,b,acc(f.z,force,mul(e,a)));
        return;
    }else{
        d=mul(h/6.f,add(total[i],b));
        b=first[i];
    }
    v1[i]=acc(tap[5],d,mul(e,acc(tap[1]*h,b,v2[i])));
    v2[i]=acc(tap[6],d,mul(e,acc(tap[2]*h,b,v3[i])));
    v3[i]=acc(tap[7],d,mul(e,acc(tap[3]*h,b,v4[i])));
    v4[i]=acc(tap[8],d,mul(e*tap[4]*h,b));
    Z inc=acc(f.x,a,acc(f.z,force,d));
    Z y=sub(inc,carry[i]);
    Z t=add(y,a);
    carry[i]=sub(sub(t,a),y);
    w[i]=t;
}
