// Same pair and same generating family, without/with F,C suffix shear.
struct RSFix{
    O6Suffix suffix;
    D void build(const double*s,const double*q,int k){
        int j=k*2;
        for(int w=0;w<3;w++){
            FM a;a.lens(s,w,j,j+3);
            double delta=k==4?0.:q[12+w]/q[9+w]-q[6];
            suffix.set(w,delta,a.c,a.d);
        }
    }
    D bool correct(FR&z,int family,const double*q,int steps,double &pivot,int&cnt)const{
        if(!suffix.correct(z.inv.alpha,z.inv.beta,z.g,family,z.geo,steps,pivot,cnt))return false;
        z.post=z.geo[7]-q[6];
        return true;
    }
};
extern "C" __global__ void rsCheck(const double*s,const double*Q,double*report,int*bad){
    int k=threadIdx.x;if(k>=5)return;
    const double*q=Q+24*k;
    FR z;z.start(q,s+24,k,k+1,k);z.recover(q[21],q[22],q);
    RSFix v;v.build(s,q,k);
    double worst=0.,restore=0.,diff=0.;
    for(int i=0;i<4;i++){
        FR m=z;int updates;double pivot;
        double e=v.suffix.compute(m.inv.alpha,m.inv.beta,m.g,i,m.geo,1.,nullptr);
        worst=fmax(worst,e);
        m.geo[1]+=4.e-8;
        if(!v.correct(m,i,q,2,pivot,updates)){atomicAdd(bad,1);continue;}
        double f[60],cd,col;
        m.put(s,f,q);m.test(f,q,cd,col);
        diff=fmax(diff,fmax(cd,col));
        for(int h=0;h<8;h++)restore=fmax(restore,fabs(m.geo[h]-z.geo[h]));
    }
    double*r=report+5*k;
    r[0]=v.suffix.shear[0];r[1]=v.suffix.shear[2];r[2]=worst;r[3]=restore;r[4]=diff;
    if(!(worst<1.e-8&&restore<1.e-5&&diff<1.e-7))atomicAdd(bad,1);
}
D bool seedRS(const double*s,const double*q,const double*tab,int n,int k,int id,int code,int seed,
  double gapl,double gaph,double scale,FR&z,double*f,double*pri){
    z.start(q,tab,id/n,id%n,k);
    int num=familyRF(z,s,q,code/2,id,seed,gapl,gaph,scale);
    if(!(num>code%2))return false;
    z.recover(z.inv.xs[code%2],z.inv.ts[code%2],q);
    z.put(s,f,q);
    z.test(f,q,pri[0],pri[1]);
    return true;
}
extern "C" __global__ void rsRecover(const double*s,const double*base,const double*tab,I n,I k,const double*Q,
 const int*roots,const int*top,I quota,I seed,double gapl,double gaph,double scale,double price,I steps,
 double*rank,double*Z,double*rep,unsigned long long*cnt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=quota)return;
    for(int a=0;a<2;a++)rank[quota*a+i]=1.e100;
    int id=top[i],code=roots[id];
    const double*q=Q+24*k;
    FR original;double f[60],pre[2];
    if(!seedRS(s,q,tab,n,k,id,code,seed,gapl,gaph,scale,original,f,pre))return;
    RSFix v;v.build(s,q,k);
    atomicAdd(cnt,1ULL);
    double pivot;int updates=0,rays=0,calls=0;
    FR changed=original;
    bool corrected=v.correct(changed,code/2,q,steps,pivot,updates);
    atomicAdd(cnt+1,(unsigned long long)updates);
    if(corrected)atomicAdd(cnt+2,1ULL);
    for(int a=0;a<2;a++){
        if(a&&!corrected)break;
        FR&t=a?changed:original;
        t.put(s,f,q);
        int j=k*2;
        double cd,col;
        t.test(f,q,cd,col);
        if(a&&!(cd<2.e-7&&col<2.e-7))break;
        atomicAdd(cnt+3+a,1ULL);
        double pen=shapeRF(s,f,j);
        if(!(pen>=0.))continue;
        FM left;left.lens(f,1,0,5);
        if(!(left.a>.11))continue;
        f[54]=left.a*FREF/(2.*4.079999998);f[55]=left.a;f[56]=left.b*FREF;
        double h[6];
        if(!rpImage(f,h,rays,calls))continue;
        int loc=a*quota+i;
        atomicAdd(cnt+5+a,1ULL);
        rank[loc]=h[0]+price*pen+sqRF(240.*fmax(0.,h[5]-.0201));
        double*d=Z+loc*64;
        for(int l=0;l<64;l++)d[l]=base[l];
        d[42+k]=id/n;d[43+k]=id%n;
        for(int l=0;l<6;l++)d[24+3*k+l]=t.g[l];
        for(int l=j;l<j+4;l++){
            double m=f[25+3*(l/2)];d[l]=f[l]*100.*(m-1.)*((l%2)?-1.:1.);
            if(l!=11)d[l+12]=f[l+12]/(l%2?1.:m);
        }
        d[23]+=h[1]/.05;
        d[48]=.0002;d[49]=0.;d[50]=16.*i+k+1;d[51]=a;
        double*b=rep+loc*16;
        for(int l=0;l<6;l++)b[l]=h[l];
        b[6]=pen;b[7]=pre[1];b[8]=col;b[9]=cd;b[10]=i;b[11]=a?updates:0.;
        b[12]=a?pivot:0.;b[13]=code;b[14]=id/n;b[15]=id%n;
    }
    atomicAdd(cnt+7,(unsigned long long)rays);atomicAdd(cnt+8,(unsigned long long)calls);
}
extern "C" __global__ void rsOrder(const double*cost,I n,I cap,int*ids,int*quota){
    __shared__ double st[2][32];
    __shared__ int index[2][32],N;
    int t=threadIdx.x;
    if(t==0)N=0;
    __syncthreads();
    for(int l=0;l<cap;l++){
        for(int a=0;a<2;a++){
            double e=1.e85;int k=-1;
            for(int j=t;j<n;j+=blockDim.x){
                double val=cost[a*n+j];
                if(val<e){
                    bool ok=true;for(int h=0;h<l;h++)ok&=ids[h*2+a]!=j;
                    if(ok){e=val;k=j;}
                }
            }
            rfMin(e,k);
            if(!(t%32)){st[a][t/32]=e;index[a][t/32]=k;}
        }
        __syncthreads();
        if(t<64){
            int a=t/32,h=t%32;
            double x=h<8?st[a][h]:1.e88;int k=h<8?index[a][h]:-1;
            rfMin(x,k);
            if(!h)ids[2*l+a]=k;
        }
        __syncthreads();
        if(ids[2*l]<0||ids[2*l+1]<0)break;
        if(!t)N++;
        __syncthreads();
    }
    if(!t)*quota=N;
}
extern "C" __global__ void rsSelect(const double*Z,const double*rep,const int*ids,I n,double*chosen,double*info){
    int j=blockIdx.x,t=threadIdx.x;
    int i=(j%2)*n+ids[j];
    if(t<64)chosen[j*64+t]=Z[i*64+t];
    if(t<16)info[j*16+t]=rep[i*16+t];
}
