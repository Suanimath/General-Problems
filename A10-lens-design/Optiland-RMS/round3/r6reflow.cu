// The end of the third element remains the actual stop. Keep both end
// vertices except the outer offset on the collapsed pair. Reverse the
// module before and after construction for the opposite order.
constexpr int RFL=18;
D void flLoad(const double*s,const double*base,int first,int flip,O6Three&z){
    int j=2*first;
    for(int i=0;i<6;i++)z.c[i]=s[j+i];
    for(int i=0;i<5;i++)z.t[i]=s[j+12+i];
    for(int i=0;i<9;i++)z.index[i]=s[24+3*first+i];
    for(int i=0;i<3;i++)z.id[i]=int(base[42+first+i]);
    if(flip)z.turn();
}
D void flPut(const double*s,int first,int flip,const O6Three&z,double x,double*f){
    int j=first*2;
    for(int i=0;i<60;i++)f[i]=s[i];
    for(int i=0;i<6;i++)f[j+i]=z.c[i];
    for(int i=0;i<5;i++)f[12+j+i]=z.t[i];
    for(int i=0;i<9;i++)f[24+3*first+i]=z.index[i];
    if(!first&&!flip)f[56]-=x*f[55];
    if(first)f[flip?23:17]+=x;
}
D void flRay(int k,double rad,double&x,double&y,double&t){
    int h=k%8;double r[8]={.43,.91,.21,.76,.76,.93,.93,.93};
    double v[8]={0.,0.,0.,.69,-.69,.90,-.90,0.};
    x=sqrt(r[h]*r[h]-v[h]*v[h])*rad;y=v[h]*rad;t=h>=2?14.*PI/180.:0.;
}
__device__ __noinline__ double flProbe(const double*f,const double*seed,bool front,double&shift,
                       double&pen,int&nray){
    XLens A;
    if(front){
        A.count=12;A.stop=5;A.rad=f[54];A.A=f[55];A.B=f[56];
        for(int i=0;i<6;i++){A.im[i]=i&1?-1:i/2;A.c[i]=f[i];A.g[i]=f[12+i];}
        for(int j=0;j<9;j++)A.n[j]=f[24+j];
    }
    double vs=0.,vu=0.,us=0.,radius[6]={};
    #pragma unroll 1
    for(int field=0;field<2;field++){
        double y0=0.,v0=0.,h=field?1./18.:1./6.;
        double err=0.,cross=0.,den=0.;
        #pragma unroll 1
        for(int w=0;w<3;w++){
            #pragma unroll 1
            for(int i=field?2:0;i<(field?8:2);i++){
                int b=w*8+i;
                XState q;
                nray++;
                if(front){
                    double px,py,t;flRay(b,f[54],px,py,t);
                    int rep=0;
                    if(!xAim(A,w,XVec{0.,sin(t),cos(t)},px,py,q,rep))return -1.;
                }else{
                    const double*r=seed+4*b;
                    q=XState{{r[0],r[1],0.},{0.,r[2],r[3]}};
                }
                #pragma unroll 1
                for(int j=0;j<12;j++){
                    XStep st;
                    if(!xStep(q,f[j],j&1?1.:f[24+3*(j/2)+w],f[12+j],st,false))return -1.;
                    // Small geometric violations are repaired in subsequent SQP.
                    // A grossly backwards segment is not a useful pilot.
                    if(j&&st.t<-.8)return -1.;
                    if(j)pen+=.01*negative(st.t);
                    radius[j/2]=fmax(radius[j/2],q.x.x*q.x.x+q.x.y*q.x.y);
                }
                double a=q.p.x/q.p.z,z=q.p.y/q.p.z;
                double x=q.x.x-a*q.x.z,y=q.x.y-z*q.x.z-(field?12.3:0.);
                y0+=y;v0+=z;err+=x*x+y*y;
                cross+=x*a+y*z;den+=a*a+z*z;
            }
        }
        vs+=(err-h*y0*y0)*h;
        vu+=(cross-h*y0*v0)*h;
        us+=(den-h*v0*v0)*h;
    }
    if(!(us>1.e-6))return -1.;
    shift=-vu/us;
    if(!(fabs(shift)<8.))return -1.;
    double ttl=shift;
    for(int j=0;j<12;j++)ttl+=f[12+j];
    if(!(ttl<96.&&f[23]+shift>4.))return -1.;
    pen+=.1*negative(80.-ttl)+negative(f[23]+shift-10.);
    for(int k=0;k<6;k++)radius[k]=sqrt(radius[k]);
    for(int j=0;j<12;j++){
       double r=radius[j/2];
       double cap=1.-r*fabs(f[j]);
       if(!(cap>-.08))return -1.;
       pen+=100.*negative(cap);
       if(j==11)break;
       if(j&1)r=fmin(r,radius[j/2+1]);
       double gap=f[12+j]+sag(f[j+1],r)-sag(f[j],r)-(j&1?0.:1.);
       if(!(gap>-3.5))return -1.;
       pen+=negative(gap);
    }
    return fmax(0.,5.e5*(vs+vu*shift));
}
extern "C" __global__ void flValidate(const double*s,const double*base,const double*rays,double*out,int*bad){
    int k=threadIdx.x;if(k>=4)return;
    int first=k<2?0:3,flip=k&1;
    O6Three a;flLoad(s,base,first,flip,a);O6Three b=a;
    b.turn();b.turn();double*w=out+8*k;
    w[0]=a.map(1).error(b.map(1));w[1]=fabs(a.petz()-b.petz());
    if(flip)b.turn();
    double f[60],shift=0.,pen=0.;int nr=0;
    flPut(s,first,flip,b,0.,f);
    w[2]=flProbe(f,rays,!first,shift,pen,nr);w[3]=shift;w[4]=pen;
    int n=0;double ref=0.,score=probeRF(s,rays,ref,n);
    w[5]=fabs(w[2]-score);w[6]=fabs(shift-ref);w[7]=nr;
    if(!(w[0]<1.e-12&&w[1]<1.e-12&&score>0.&&w[5]<1.e-6&&w[6]<1.e-7&&nr==24))atomicAdd(bad,1);
}
D double flPick(unsigned int &x){x=rfMix(x+0x9e3779b9u);return (x+.5)*2.3283064365386962890625e-10;}
D int flId(unsigned int &x,int n,const int*ids){return ids[int(flPick(x)*n)];}
extern "C" __global__ void flIndex(I n,const int*valid,int*ids,int*count){
    if(threadIdx.x)return;
    int q=0;for(int j=0;j<n;j++)if(valid[j])ids[q++]=j;
    count[0]=q;
}
D bool flGenerate(const double*s,const double*base,const double*tab,const int*ids,int n,int input,int id,
           int group,double stretch,O6Three&orig,O6Reflow&rec,double&freePower){
    int first=group<2?0:3,flip=group&1;
    flLoad(s,base,first,flip,orig);
    rec.z=orig;
    // Retain, swap, exchange one, and joint real-catalogue starts.
    unsigned int seed=rfMix((id+1)*149u+(input+group*3919u)*1169u);
    int b=id%12;
    int q=flPick(seed)<.5?1:0,v=flPick(seed)<.5?1:2;
    int row[3]={orig.id[q],orig.id[2],orig.id[2]};
    row[v]=orig.id[1-q];
    if(b>=3&&b<=5)row[b-3]=flId(seed,n,ids);
    if(b>=6&&b<=8)for(int k=0;k<3;k++)if(k!=b-6)row[k]=flId(seed,n,ids);
    if(b>=9)for(int k=0;k<3;k++)row[k]=flId(seed,n,ids);
    for(int k=0;k<3;k++)rec.z.replace(k,row[k],tab+3*row[k]);
    double x=0.,T=orig.t[0]+orig.t[1]+orig.t[2];
    if(id%4&&group!=1){
        double a=flPick(seed);a*=a;
        double b0=fmin(9.,(T-2.)*.75);
        x=(group==0&&flPick(seed)<.4)?-a*11.:a*b0;
        x*=stretch;
    }
    if(!rec.collapse(orig,x))return false;
    double u=flPick(seed),h=flPick(seed),t=flPick(seed);
    if(id&16)h*=h;
    if(id&32)u=1.-(1.-u)*(1.-u);
    if(!rec.lengths(orig,u,h,t))return false;
    freePower=(flPick(seed)*2.-1.)*.092;
    return true;
}


D void flStore(const O6Three&w,int first,double*Z){
    int j=first*2;
    for(int i=0;i<3;i++)Z[42+first+i]=w.id[i];
    for(int i=0;i<9;i++)Z[24+3*first+i]=w.index[i];
    for(int k=0;k<6;k++){
       double n=w.index[3*(k/2)+1];
       Z[j+k]=100.*w.c[k]*(n-1.)*(k&1?-1.:1.);
       if(k<5)Z[j+k+12]=w.t[k]/(k&1?1.:n);
    }
}
extern "C" __global__ void flScan(const double*s,const double*base,const double*tab,const int*ids,I n,
       I group,I seed,double stretch,double price,I total,I off,I len,const double*rays,
       double*cost,double*rows,unsigned long long*counts){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=len)return;
    int id=off+idx,arm=blockIdx.y;
    const int first=group<2?0:3,flip=group&1;
    O6Three orig;O6Reflow rec;
    double p0=0.,p[2];int nr=0;
    int dest=id+arm*total;
    cost[dest]=1.e95;
    unsigned long long*k=counts+8*arm;atomicAdd(k,1ULL);
    if(!flGenerate(s,base,tab,ids,n,seed,id,group,stretch,orig,rec,p0))return;
    atomicAdd(k+1,1ULL);
    int m=2;
    if(arm)m=rec.powers(p);
    else{p[0]=p0;p[1]=-p0;}
    atomicAdd(k+2,(unsigned long long)m);
    double best=1.e80;
    for(int i=0;i<m;i++){
       if(!rec.restore(p[i]))continue;
       atomicAdd(k+3,1ULL);
       double e=rec.closure(orig,1),ttl=fabs(rec.z.length()+rec.x-orig.length());
       if(!(e<2.e-8&&ttl<1.e-9&&(!arm||fabs(rec.price)<1.e-9)))continue;
       atomicAdd(k+4,1ULL);
       O6Three w=rec.z;if(flip)w.turn();
       double f[60],shift=0.,pen=0.;
       flPut(s,first,flip,w,rec.x,f);
       double t=flProbe(f,rays,!first,shift,pen,nr);
       if(!(t>=0.))continue;
       atomicAdd(k+5,1ULL);
       double val=t+price*pen;
       if(val<best){
          best=val;double*r=rows+RFL*dest;
          r[0]=id;r[1]=i;r[2]=p[i];r[3]=val;r[4]=t;r[5]=pen;r[6]=shift;
          r[7]=e;r[8]=ttl;r[9]=rec.price;r[10]=rec.closure(orig,0);r[11]=rec.closure(orig,2);
          r[12]=rec.x;r[13]=rec.y;r[14]=rec.l;
          for(int j=0;j<3;j++)r[15+j]=w.id[j];
       }
    }
    if(best<1.e78){cost[dest]=best;atomicAdd(k+6,1ULL);}
    atomicAdd(k+7,(unsigned long long)nr);
}
extern "C" __global__ void flBuild(const double*s,const double*base,const double*tab,const int*ids,I n,
         I group,I seed,double stretch,I total,const int*pick,I take,const double*rows,I mode,
         double*z,double*info,int*bad){
    int i=threadIdx.x;if(i>=take)return;
    int id=pick[i];int first=group<2?0:3,flip=group&1;
    const double*q=rows+RFL*(mode*total+id);
    double p0;O6Three orig;O6Reflow rec;
    if(!flGenerate(s,base,tab,ids,n,seed,id,group,stretch,orig,rec,p0)
            ||!rec.restore(q[2])||fabs(rec.closure(orig,1))>2.e-8){atomicAdd(bad,1);return;}
    O6Three w=rec.z;if(flip)w.turn();
    double*dst=z+i*64;
    for(int j=0;j<64;j++)dst[j]=base[j];
    flStore(w,first,dst);
    if(group==2)dst[17]+=rec.x;
    dst[23]+=q[6]/.05;
    bool diff=false;
    for(int k=24;k<42;k++)diff|=fabs(dst[k]-base[k])>1.e-14;
    dst[48]=.002;dst[49]=0.;dst[50]=16.*(group*10000+i)+int(diff);dst[51]=mode;
    for(int j=0;j<RFL;j++)info[RFL*i+j]=q[j];
}
