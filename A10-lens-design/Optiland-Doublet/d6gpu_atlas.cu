// Exact finite-aperture glass chords, with a shared empirical response
// matrix for each archived source. FP64. All distances, collision checks,
// selection, geometry transport, merit, and work counters are device-side.
__device__ __constant__ double unit_atlas[7]={.07,.30,.30,1.25,.085,.4,.45};
__device__ inline bool model_atlas(const double *z,const double *g,double *s){
    const double f=100.+z[8];
    for(int i=0;i<3;i++){s[i]=.01*z[i];s[4+i]=10.*z[i+3];}
    if(!(s[4]>=2.&&s[5]>0.&&s[6]>=2.))return false;
    s[3]=0.;s[8]=6.25;s[9]=f;
    Matrix6 d=train6(s,g[1],g[4]);
    if(!(d.a>.1&&d.a<80.))return false;
    s[3]=(d.c+1./f)/((1.-g[4])*d.a);
    s[7]=d.a*f+.1*z[6];
    return s[7]>5.;
}
// Positive 2-ring rule. At zero field one ray stands for the whole
// ring. At nonzero fields use a signed pair at x=+r/sqrt(2), and give
// their x reflections implicitly. The y centroid is common to all colours.
__device__ inline bool small_atlas(const double *z,const double *g,int slot,double *res,double &merit,
                                    double &penalty,int &emitted){
    double s[10];
    merit=1.e90;penalty=0.;
    if(!model_atlas(z,g,s)||(slot==10&&s[0]<0.))return false;
    double R[4]={},step=1.e50,cl=1.;
    int p=0;
    for(int f=0;f<3;f++){
        int start=p,q=f?4:2;
        double ang=.02617993877991494365*f,sy=0.,ideal=s[9]*tan(ang);
        for(int k=0;k<3;k++)for(int j=0;j<q;j++){
            double t=(j&1)?.78867513459481288225:.21132486540518711775;
            double xx=6.25*sqrt(f?t*.5:t),yy=f?(j<2?xx:-xx):0.;
            double slope[2],v[2];
            emitted++;
            if(!fixed6(s,g,slot,k,ang,xx,yy,slope,v,R,step,cl))return false;
            res[p++]=v[0];res[p++]=v[1]-ideal;sy+=v[1]-ideal;
        }
        sy/=3*q;
        double sc=1./(.06*sqrt(double(q)));
        for(int i=start;i<p;i+=2){res[i]*=sc;res[i+1]=(res[i+1]-sy)*sc;}
    }
    double value=0.;
    for(int i=0;i<60;i++)value+=res[i]*res[i];
    if(!(value<1.e12))return false;
    merit=value;
    Matrix6 F=train6(s,g[0],g[3]),C=train6(s,g[2],g[5]);
    double axial=fabs(F.a/F.c-C.a/C.c);
    penalty=sq6(fmax(0.,axial-.1))+.01*sq6(fmax(0.,60.-s[7]));
    double h=fmax(R[0],R[1]),b=fmax(R[2],R[3]);
    for(int i=0;i<2;i++){
        double r=i?b:h,c=s[2*i],d=s[2*i+1];
        if(!(r*fmax(c*c,d*d)<1.)){penalty+=1.e5;continue;}
        penalty+=sq6(fmin(0.,s[4+2*i]+sag6(d,r)-sag6(c,r)-1.));
    }
    double r=fmin(h,b);
    penalty+=sq6(fmin(0.,s[5]+sag6(s[2],r)-sag6(s[1],r)));
    return isfinite(penalty);
}
extern "C" __global__ void atlas_build(int H,const double *X,const double *G,const int *S,double *R,int *nr){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=H*15)return;
    int i=b/15,k=b%15;
    double z[9],loss=0.,pen=0.,res[60]={};
    for(int j=0;j<9;j++)z[j]=X[9*i+j];
    if(k>0){
        int h=(k-1)/2;
        z[h]+=((k&1)?1.:-1.)*1.e-5*unit_atlas[h];
    }
    int rays=0;
    bool ok=small_atlas(z,G+6*i,S[i],res,loss,pen,rays);
    double *q=R+62*b;
    for(int j=0;j<60;j++)q[j]=res[j];
    q[60]=ok?loss:1.e90;q[61]=pen;
    atomicAdd(nr,rays);
}
extern "C" __global__ void atlas_invert(int H,const double *R,const double *Q,const double *G,
                                    double *J,double *B,double *score,int *ok,int *count){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=H)return;
    R+=15*62*k;J+=7*60*k;B+=7*7*k;G+=6*k;
    ok[k]=0;
    for(int j=0;j<15;j++)if(!(R[62*j+60]<1.))return;
    double T[7][14]={};
    for(int j=0;j<7;j++){
        for(int i=0;i<60;i++)J[60*j+i]=(R[(2*j+1)*62+i]-R[(2*j+2)*62+i])/.00002;
        for(int p=0;p<=j;p++){
            double a=0.;
            for(int i=0;i<60;i++)a+=J[60*j+i]*J[60*p+i];
            T[j][p]=T[p][j]=a;
        }
        T[j][j]+=2.e-6;T[j][7+j]=1.;
    }
    for(int j=0;j<7;j++){
        double v=T[j][j];
        if(!(v>1.e-9))return;
        for(int i=0;i<14;i++)T[j][i]/=v;
        for(int p=0;p<7;p++)if(p!=j){
            v=T[p][j];
            for(int i=0;i<14;i++)T[p][i]-=v*T[j][i];
        }
    }
    for(int j=0;j<7;j++)for(int i=0;i<7;i++)B[7*j+i]=T[j][7+i];
    score[k]=Q[k]-R[60];
    ok[k]=vd6(G)<vd6(G+3)?1:-1;
    atomicAdd(count+(ok[k]<0),1);
}
// The distance only chooses which local correction to apply. It is never
// treated as a predictor of absolute attainable score. In addition to Vd,
// both index and the d-line fractions of the F-C interval participate.
extern "C" __global__ void atlas_dist(int n,int H,const double *cat,const double *G,const int *keep,
                                     const int *ok,double *D){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=2*n*H)return;
    int i=b%n,k=b/n;
    if(!keep[i]||!ok[k/2]){D[b]=1.e90;return;}
    const double *g=cat+3*i,*p=G+3*k;
    double r=(g[1]-g[2])/(g[0]-g[2]),y=(p[1]-p[2])/(p[0]-p[2]);
    D[b]=sq6((g[1]-p[1])/.07)+sq6(log(vd6(g)/vd6(p))/.11)+sq6((r-y)/.007);
}
extern "C" __global__ void atlas_owner(int n,int H,int base,int nrun,const double *cat,const int *keep,
                                const int *ok,const double *D,const double *Q,int *owners,int *counters){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=nrun)return;
    int b=base+idx,l=b/n,r=b%n;
    owners[b]=0;
    if(!keep[l]||!keep[r]||l==r)return;
    int orient=vd6(cat+3*l)<vd6(cat+3*r)?1:-1;
    int way=orient<0;
    double best=1.e99;int winner=-1;
    bool old=false;
    for(int i=0;i<H;i++)if(ok[i]==orient){
        double x=D[(2*i)*n+l]+D[(2*i+1)*n+r];
        if(x<=1.e-23)old=true;
        double score=x+.25*Q[i]/.005;
        if(score<best){best=score;winner=i;}
    }
    if(winner<0)return;
    atomicAdd(counters+way+2,1);
    if(old){atomicAdd(counters+way+4,1);return;}
    owners[b]=orient*(winner+1);
}
__device__ inline bool transport_atlas(const double *old,const double *g,const double *p,double *z,double *f){
    f[0]=f[1]=(g[1]-1.)/(p[1]-1.);
    f[2]=(g[4]-1.)/(p[4]-1.);
    f[3]=p[1]/g[1];f[4]=1.;f[5]=p[4]/g[4];f[6]=1.;
    for(int j=0;j<7;j++)z[j]=old[j]*f[j];
    z[7]=old[7];z[8]=old[8];
    return true;
}
__device__ inline double chord_atlas(const double *R,const double *J,const double *inv,const double *r,
                           const double *scale,double *z){
    double b[7]={},d[7]={},norm=0.,maxabs=0.;
    for(int j=0;j<7;j++)for(int i=0;i<60;i++)b[j]+=J[60*j+i]*(r[i]-R[i]);
    for(int j=0;j<7;j++){
        for(int p=0;p<7;p++)d[j]-=inv[j*7+p]*b[p];
        maxabs=fmax(maxabs,fabs(d[j]));
    }
    const double fraction=fmin(1.,1.7/fmax(maxabs,1.e-10));
    for(int j=0;j<7;j++){
        d[j]*=fraction;norm+=d[j]*d[j];
        z[j]+=unit_atlas[j]*scale[j]*d[j];
    }
    double prediction=0.;
    for(int i=0;i<60;i++){
        double x=r[i];
        for(int j=0;j<7;j++)x+=J[60*j+i]*d[j];
        prediction+=x*x;
    }
    return prediction+1.e-5*norm;
}
__device__ inline void scan_atlas(int n,int b,int owner,const double *cat,const double *X,const double *G,
        const int *S,const double *R,const double *J,const double *inv,const double *offset,
        double *rating,int only,double *seed,int &emitted,int &success){
    int k=abs(owner)-1;
    double g[6],z[9],scale[7],r[60];
    for(int j=0;j<3;j++){g[j]=cat[3*(b/n)+j];g[j+3]=cat[3*(b%n)+j];}
    R+=k*15*62;J+=k*7*60;inv+=k*49;
    transport_atlas(X+9*k,G+6*k,g,z,scale);
    double bias=offset[k];
    for(int t=0;t<3;t++){
        if(only>=0&&((only==0&&t==0)||((only==1||only==2)&&t==1)||(only==3&&t==2)))break;
        double value,pen;
        if(!small_atlas(z,g,S[k],r,value,pen,emitted))break;
        success++;
        rating[t==0?0:t+1]=value+pen+bias;
        if(t<2){
            double h=chord_atlas(R,J,inv,r,scale,z);
            if(!t)rating[1]=h+bias;
        }
    }
    if(seed)for(int j=0;j<9;j++)seed[j]=z[j];
}
extern "C" __global__ void atlas_score(int n,int base,int nrun,const int *owner,const double *cat,
        const double *X,const double *G,const int *S,const double *R,const double *J,const double *inv,
        const double *offset,double *scores,int *counters){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nrun)return;
    int b=base+i,k=owner[b];
    double ratings[4]={1.e90,1.e90,1.e90,1.e90};
    if(k){
        int emitted=0,success=0;
        scan_atlas(n,b,k,cat,X,G,S,R,J,inv,offset,ratings,-1,nullptr,emitted,success);
        atomicAdd(counters+6+(k<0),emitted);
        atomicAdd(counters+8+(k<0)*4+success,1);
    }
    for(int j=0;j<4;j++)scores[j*n*n+b]=ratings[j];
}
// Disjoint deterministic catalogue stripes in each orientation. A global
// minimum can never disappear because it wins the stripe containing it.
extern "C" __global__ void atlas_select(int n,int L,const int *owners,const double *scores,
                                         int *selected,double *criterion,int *flag){
    int a=blockIdx.y,way=a/4,t=a%4,k=blockIdx.x,i=threadIdx.x;
    __shared__ double mins[128];__shared__ int picks[128];
    double val=1.e90;int winner=-1;
    // Each stripe consists of whole warps. This also keeps the reads adjacent.
    for(int j=128*k+i;j<n*n;j+=128*L){
        int owner=owners[j];
        if(!owner||((owner<0)!=way))continue;
        double v=scores[t*n*n+j];
        if(t==1&&!(scores[2*n*n+j]<1.e5))continue;
        if(before6(v,j,val,winner)){winner=j;val=v;}
    }
    minimum6(val,winner,mins,picks);
    if(i==0){
        if(picks[0]<0||!(mins[0]<1.e7))atomicExch(flag,1);
        selected[a*L+k]=picks[0];criterion[a*L+k]=mins[0];
    }
}
extern "C" __global__ void atlas_make(int n,int L,const int *owner,const int *selected,const double *cat,
        const double *X,const double *G,const int *S,const double *R,const double *J,const double *inv,
        const double *offset,double *x,double *g,int *ids,int *slot,int *origin,int *counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=8*L)return;
    int b=selected[i],h=owner[b],k=abs(h)-1;
    int emitted=0,success=0;
    double r[4];
    scan_atlas(n,b,h,cat,X,G,S,R,J,inv,offset,r,(i/L)%4,x+9*i,emitted,success);
    x[9*i+8]=.99999998;
    ids[2*i]=b/n;ids[2*i+1]=b%n;
    for(int j=0;j<3;j++){g[6*i+j]=cat[3*(b/n)+j];g[6*i+3+j]=cat[3*(b%n)+j];}
    slot[i]=S[k];origin[i]=k;
    atomicAdd(counts+16+i/L,emitted);
}
// Collapse each cohort to the minimum of penalized merit and the first
// two minima strictly feasible on the screening grid. Keep all endpoints
// in the JSON separately for reproducible re-ranking and failure auditing.
extern "C" __global__ void atlas_finish(int L,const double *val,const int *valid,const double *A,
                                  int *winners,double *counts,int *flag){
    int a=threadIdx.x;
    if(a>=8)return;
    int candidate=-1,best=-1,next=-1;
    double u=1.e90,v=1.e90,w=1.e90;
    double *count=counts+8*a;
    for(int i=0;i<8;i++)count[i]=0.;
    for(int i=a*L;i<(a+1)*L;i++){
        const double *p=A+32*i;
        count[0]+=p[28];count[1]+=p[30];
        if(valid[i]<1||!(val[i]<1.e10))continue;
        count[2]+=1.;
        if(val[i]<u){candidate=i;u=val[i];}
        if(!(p[27]>=0.))continue;
        count[3]+=1.;
        if(p[26]<v){next=best;w=v;best=i;v=p[26];}
        else if(p[26]<w){next=i;w=p[26];}
    }
    count[4]=u;count[5]=v;count[6]=w;count[7]=next>=0?2.:(best>=0?1.:0.);
    if(candidate<0){atomicExch(flag,1);return;}
    winners[3*a]=candidate;
    winners[3*a+1]=best<0?candidate:best;
    winners[3*a+2]=next<0?candidate:next;
}
