// Four Lawson start stages (0..3) or predictor (4) and corrector (5).
extern "C" __global__ void twin(int u,int mode,int s,int average,int store_both,
        float h,float fx,float fy,const int *idx,const Z *phase,const float *screen,
        const float4 *weight,const float *tap,const Z *raw0,const Z *raw1,Z *w,
        Z *carry,Z *v1,Z *v2,Z *v3,Z *v4,Z *tmp,Z *total,Z *first,
        const float4 *stage,Z *lag){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=u)return;
    int j=idx[i];
    const float4 f=weight[i],op=stage[i];
    const float e=1.f+f.x,r=f.y,C=op.x,c=op.w;
    if(!i){
        if(mode==4)tmp[0]=mul(C,w[0]);
        else if(mode==0||mode==1)tmp[0]=mul(r,w[0]);
        else if(mode==2)tmp[0]=mul(e,w[0]);
        else w[0]=mul(e,w[0]);
        return;
    }
    if(j<0){tmp[i]=z();return;}
    const Z a=w[i],force=i==4?z(fx,fy):z();
    const Z rot=phase[i];
    const Z plain=mul(h*screen[i],turn(raw0[j],rot,-s));
    const Z other=average?mul(h*screen[i],turn(raw1[j],rot,s)):plain;
    const Z g=average?mul(.5f,add(plain,other)):plain;
    const Z second=store_both?g:other;
    // Tap vector stores u, r(4), a(4), b(5), d(5).
    Z delta,ph;
    if(mode==4){
        first[i]=g;
        Z pred=mul(tap[0],g);
        pred=acc(tap[1],v1[i],pred);
        pred=acc(tap[2],v2[i],pred);
        pred=acc(tap[3],v3[i],pred);
        pred=acc(tap[4],v4[i],pred);
        tmp[i]=acc(C,pred,acc(op.y,force,mul(C,a)));
        return;
    }else if(mode==5){
        ph=mul(op.z,g);
        delta=acc(tap[14],ph,mul(e,acc(tap[9],first[i],v1[i])));
    }else if(mode<2){
        if(mode==0){
            first[i]=store_both?g:plain;
            total[i]=mul(e,g);
            lag[i]=mul((1.f-3.f*c+2.f*c*c)*e,second);
        }else{
            total[i]=acc(2.f*r,g,total[i]);
            lag[i]=acc((2.f*c-2.f*c*c)*r,second,lag[i]);
        }
        tmp[i]=acc(.5f*(!mode?r:1.f),g,acc(f.z/(1.f+r),force,mul(r,a)));
        return;
    }else if(mode==2){
        total[i]=acc(2.f*r,g,total[i]);
        lag[i]=acc((2.f*c-2.f*c*c)*r,second,lag[i]);
        tmp[i]=acc(r,g,acc(f.z,force,mul(e,a)));
        return;
    }else{
        delta=mul(1.f/6.f,add(total[i],g));
        ph=acc(2.f*c*c-c,second,lag[i]);
    }
    Z initial=first[i];
    v1[i]=acc(tap[5],delta,acc(tap[15],ph,mul(e,acc(tap[10],initial,v2[i]))));
    v2[i]=acc(tap[6],delta,acc(tap[16],ph,mul(e,acc(tap[11],initial,v3[i]))));
    v3[i]=acc(tap[7],delta,acc(tap[17],ph,mul(e,acc(tap[12],initial,v4[i]))));
    v4[i]=acc(tap[8],delta,acc(tap[18],ph,mul(e*tap[13],initial)));
    Z inc=acc(f.x,a,acc(f.z,force,delta));
    Z y=sub(inc,carry[i]);
    Z t=add(y,a);
    carry[i]=sub(sub(t,a),y);
    w[i]=t;
}
