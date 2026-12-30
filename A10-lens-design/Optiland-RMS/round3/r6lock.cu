// Read the incoming state once; all six variable surfaces are behind
// the stop. R6 encodes image distance as a defocus measured from f*A.
extern "C" __global__ void rlStart(const double*s,const double*base,const double*rays,LkRef*q,
                                     double*test,int*bad){
    int t=threadIdx.x;
    if(t==0){
        flLoad(s,base,3,0,q->original);
        for(int w=0;w<3;w++){
            O6Matrix&m=q->pre[w];m.reset();
            for(int j=0;j<6;j++){
                double n=s[24+3*(j/2)+w];
                m.lens(s[j]*(n-1.)*(j&1?-1.:1.));m.space(s[12+j]/(j&1?1.:n));
            }
        }
        q->init(s[23],s[57]/(2.*s[58]),tan(14.*PI/180.),12.);
    }
    __syncthreads();
    if(t>=12)return;
    int w=t/4,k=t%4;int h=k==0?1:k==1?5:k==2?6:7;
    const double*r=rays+4*(8*w+h);
    XState a={{r[0],r[1],0.},{0.,r[2],r[3]}};
    for(int j=0;j<6;j++){
        XStep b;
        if(!xStep(a,s[j],j&1?1.:s[24+3*(j/2)+w],s[12+j],b,j>0)){atomicAdd(bad,1);return;}
    }
    q->ray[t]={a.x.x,a.x.y,a.x.z,a.p.x,a.p.y,a.p.z};
    V v;Hit dest;
    LkTrip trial;trial.start(*q);LkV c[6],x,y;
    for(int m=0;m<6;m++)c[m]=trial.style.c[m];
    if(!trial.one(*q,t,c,x,y)||!trace(s,5,V{0.,r[2],r[3]},r[0],r[1],w,false,v,dest)){
        atomicAdd(bad,1);return;
    }
    test[t]=fmax(fabs(v.x-x.z),fabs(v.y-y.z));
    if(!(test[t]<1.e-9))atomicAdd(bad,1);
}
extern "C" __global__ void rlDraw(const double*s,const double*rays,const LkRef*q,const double*cat,
        const int*pool,const int*ids,int n,int mode,int seed,double stretch,int it,double blend,
        int N,int off,int cap,double*rows,int*count){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=cap)return;
    t+=off;int arm=blockIdx.y;
    double*a=rows+LKLEN*(arm*N+t);a[0]=1.e80;
    int*f=count+arm*LKCOUNT;atomicAdd(f,1);
    LkTrip j;
    if(!lkSample(*q,3,cat,pool,ids,n,mode,t,seed,s[17],s[23],stretch,j))return;
    atomicAdd(f+1,1);
    int nr=0;
    bool ok=lkSolve(*q,j,it,arm?blend:0.,a+4,nr);atomicAdd(f+2,nr);
    if(!ok)return;
    atomicAdd(f+3,1);
    double z[60],pen=0.,shift=0.;
    flPut(s,3,0,j.style,j.left,z);z[23]+=j.right;
    O6Matrix user=q->pre[1];
    for(int i=6;i<=11;i++){
        double m=z[25+3*(i/2)];
        if(i==6)user.space(j.left);
        user.lens(z[i]*(m-1.)*(i&1?-1.:1.));
        user.space(z[12+i]/(i&1?1.:m));
    }
    a[18]=fabs(-1./user.c-s[57]);
    if(!(a[18]<1.e-8))return;
    atomicAdd(f+4,1);
    nr=0;double e=flProbe(z,rays,false,shift,pen,nr);
    atomicAdd(f+5,nr);if(!(e>=0.))return;
    atomicAdd(f+6,1);
    if(pen==0.)atomicAdd(f+7,1);
    if(!(pen<3.))return;
    atomicAdd(f+8,1);
    double merit=e+1.e3*pen;
    if(!(merit<1.e6))return;
    atomicAdd(f+9,1);
    a[0]=merit;
    for(int i=0;i<3;i++)a[1+i]=j.style.id[i];
    a[19]=e;a[20]=pen;a[21]=shift;a[22]=user.a;a[23]=user.b;
    a[24]=j.left;a[25]=j.right;a[26]=t;a[27]=mode;
}
extern "C" __global__ void rlSave(const double*s,const double*base,const LkRef*q,const double*cat,
        const int*pool,const int*ids,int n,int mode,int seed,double stretch,int N,int count,
        const double*rows,const int*pick,double*out,double*record,int*bad){
    int i=threadIdx.x;if(i>=2*count)return;
    int t=pick[i],arm=i%2;
    if(t<0||t>=N){atomicAdd(bad,1);return;}
    const double*a=rows+LKLEN*(arm*N+t);
    LkTrip j;
    if(!lkSample(*q,3,cat,pool,ids,n,mode,t,seed,s[17],s[23],stretch,j)||!lkReplay(*q,j,a+4)){
         atomicAdd(bad,1);return;
    }
    for(int k=0;k<3;k++)if(a[k+1]!=j.style.id[k])atomicAdd(bad,1);
    for(int k=0;k<LKLEN;k++)record[i*LKLEN+k]=a[k];
    double*z=out+64*i;
    for(int k=0;k<64;k++)z[k]=base[k];
    flStore(j.style,3,z);z[17]+=j.left;z[23]+=a[21]/.05;
    bool diff=false;for(int k=24;k<42;k++)diff|=fabs(z[k]-base[k])>1.e-14;
    z[48]=.002;z[49]=0.;z[50]=16.*(10000*mode+i)+int(diff);z[51]=arm;
}
