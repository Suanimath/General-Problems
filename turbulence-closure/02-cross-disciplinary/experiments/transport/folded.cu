// Only the rows / columns at |k|=K are wanted. On the 3K grid their
// roots of unity have period three. Produce four complex line transforms.
extern "C" __global__ void thirds(int M,const double *v,const double *obs,
             Z *lines,double *total,double4 *vertical){
    // 12 complete rows per block. Each warp visits one row at stride 32.
    int tile=blockIdx.x%(M/12),b=blockIdx.x/(M/12);
    int lane=threadIdx.x%32,w=threadIdx.x/32,y=12*tile+w;
    __shared__ Z values[12][32];
    double eps=obs[b*STRIDE+EPS];
    double a[5]={};
    int R=M*M;
    v+=b*2*R;
    for(int off=0;off<M;off+=32){
        int x=off+lane;
        if(x<M){
            double u=v[y*M+x],r=v[R+y*M+x];
            double c=eps>0.?eps/(eps+u*u+r*r):0.;
            u*=c; r*=c;
            values[w][lane]={u,r};
            int rem=x%3;
            double re=rem==0?1.:-.5;
            double im=rem==0?0.:(rem==1?-.86602540378443864676:.86602540378443864676);
            a[0]+=u*re;a[1]+=u*im;a[2]+=r*re;a[3]+=r*im;
            a[4]+=c*c;
        }
        __syncthreads();
        // Reduce six vertical samples at once, without strided reads of v.
        if(w<2 && x<M){
            int base=w*6;
            Z s0=add(values[base][lane],values[base+3][lane]);
            Z s1=add(values[base+1][lane],values[base+4][lane]);
            Z s2=add(values[base+2][lane],values[base+5][lane]);
            double4 t={s0.x-.5*(s1.x+s2.x),.86602540378443864676*(s2.x-s1.x),
                       s0.y-.5*(s1.y+s2.y),.86602540378443864676*(s2.y-s1.y)};
            vertical[(b*(M/6)+tile*2+w)*M+x]=t;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<5;++i){
        #pragma unroll
        for(int d=16;d;d/=2)a[i]+=__shfl_down_sync(0xffffffff,a[i],d);
    }
    if(!lane){
        lines[(b*4)*M+y]={a[0],a[1]};
        lines[(b*4+1)*M+y]={a[2],a[3]};
        total[b*M+y]=a[4];
    }
}

extern "C" __global__ void rows(int M,const double4 *vertical,const double *total,
                                             double *obs,Z *lines){
    int x=threadIdx.x,b=blockIdx.x;
    double v[1]={};
    if(x<M){
        double4 a={};
        for(int t=0;t<M/6;++t){
            double4 q=vertical[(b*(M/6)+t)*M+x];
            a.x+=q.x;a.y+=q.y;a.z+=q.z;a.w+=q.w;
        }
        lines[(b*4+2)*M+x]={a.x,a.y};
        lines[(b*4+3)*M+x]={a.z,a.w};
        v[0]=total[b*M+x];
    }
    sum_block(v);
    if(!x){
        double *s=obs+b*STRIDE;
        s[GAIN]=v[0]>0.?1.5*s[TAPER]/v[0]:0.;
    }
}

extern "C" __global__ void line_prep(int B,int M,int U,int P,const int *idx,
            const Z *features,const double *op,const double *obs,const Z *w,
            const Z *phase,const Z *line,Z *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*P)return;
    int b=i/P,p=i%P,j=idx[p];
    Z s={};
    if(j>=0){
        s=mul(w[b*U+j],conjz(phase[b*U+j]));
    }else if(op[2*P+p]!=0. || op[3*P+p]!=0.){
        int x=p%(M/2+1),y=p/(M/2+1);
        bool left=x==M/3;
        bool neg=!left && y>M/2;
        int h=left?y:(neg && x?M-x:x);
        int f=(b*4+(left?0:2))*M+h;
        Z a=add(times(line[f],op[2*P+p]),times(line[f+M],op[3*P+p]));
        s=rot(neg?conjz(a):a,obs[b*STRIDE+GAIN]);
    }
    #pragma unroll
    for(int k=0;k<4;++k)out[(b*4+k)*P+p]=mul(s,features[k*P+p]);
}
