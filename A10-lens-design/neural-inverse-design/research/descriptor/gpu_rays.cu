// DG CUDA implementation in double precision. A tangent lane carries one derivative.
// z: 10 scaled curvatures, 8 gaps, image distance, 6 indices each for d, C and F.
#define DEV __device__ __forceinline__
using U = unsigned long long;
struct D {
    double a,d;
    DEV D(double x=0.,double y=0.):a(x),d(y){}
    DEV D operator-()const{return D(-a,-d);}
};
DEV D operator+(D x,D y){return D(x.a+y.a,x.d+y.d);}
DEV D operator-(D x,D y){return D(x.a-y.a,x.d-y.d);}
DEV D operator*(D x,D y){return D(x.a*y.a,x.d*y.a+x.a*y.d);}
DEV D operator/(D x,D y){double t=x.a/y.a;return D(t,(x.d-t*y.d)/y.a);}
DEV D root(D x){double r=sqrt(x.a);return D(r,.5*x.d/r);}
DEV D ab(D x){return x.a<0.?-x:x;}
DEV D get(const double *z,int j,int col){return D(z[j],j+1==col);}
DEV D getk(const double *v,int col){return D(v[0],col==0?0.:v[col]);}
DEV double save(D x,int col){return col==0?x.a:x.d;}
DEV D cur(const double *z,int i,int col){
    return i==5?D(0.):.01*get(z,i-(i>5),col);
}
DEV D gap(const double *z,int i,int col){
    if(i==4||i==5)return D(i==4?14.2530593:12.4281291);
    return get(z,10+i-2*(i>5),col);
}
DEV int medium(int i){
    return i==0?0:i==2?1:i==3?2:i==6?3:i==7?4:i==9?5:-1;
}
DEV D index_after(const double *z,int i,int l,int col){
    int m=medium(i);
    return m<0?D(1.):get(z,19+6*l+m,col);
}
DEV void fail(int *err,int id){atomicMax(err,id);}
DEV int tid(){return int(blockIdx.x*blockDim.x+threadIdx.x);}
extern "C" __global__ void paraxial(const double *Z,int B,int K,double *out,int *err){
    int q=tid(),j=q%K,b=q/K;
    if(b>=B)return;
    const double *z=Z+37*b;
    D a=1.,c=0.,d=1.,m=1.,e=0.,f,ep,back,scale;
    #pragma unroll 1
    for(int i=0;i<11;++i){
        D n=index_after(z,i,0,j),power=cur(z,i,j)*(n-m);
        if(i==5){ep=e/a;scale=a;}
        c=c-a*power;d=d-e*power;
        if(i==10){f=-1./c;back=f*a;}
        D h=gap(z,i,j)/n;
        a=a+h*c;e=e+h*d;m=n;
    }
    if(!(fabs(f.a)>1e-6&&fabs(f.a)<1e6&&fabs(ep.a)<1e6))fail(err+b,1);
    out+=(b*4)*K+j;
    out[0]=save(f,j);out[K]=save(ep,j);out[2*K]=save(back,j);out[3*K]=save(scale,j);
}

// Each tangent recomputes the primal in registers. Only one logical ray per
// (candidate, wavelength, source ray) is differentiated. No finite differences.
extern "C" __global__ void propagate(const double *Z,const double *par,const double *rays,
          int B,int K,int N,double diameter,double *Y,double *H,double *quality,int *err){
    int q=tid(),j=q%K,t=q/K,b=t/(3*N);
    if(b>=B)return;
    const double *z=Z+37*b;
    const double *p=rays+5*(t%N);
    int l=t/N%3;
    D ep=getk(par+(4*b+1)*K,j);
    D X=.5*diameter*p[0],A=.5*diameter*p[1]-ep*p[4],u=0.,v=p[2],w=p[3],m=1.;
    double previous=0.,least=1.e30,cosmin=1.;
    #pragma unroll 1
    for(int i=0;i<11;++i){
        D c=cur(z,i,j),d=gap(z,i,j),n=index_after(z,i,l,j);
        D L=w-c*(X*u+A*v),R2=X*X+A*A;
        D delta=n*n-m*m,disc=L*L-c*c*m*m*R2;
        if(!(L.a>0&&disc.a>0&&disc.a+delta.a>0)){fail(err+b,10+i);return;}
        D a=root(disc),r=root(disc+delta),s=c*R2*w/(L+a);
        D px=X+s*(u/w),py=A+s*(v/w),cap=1.-c*s;
        if(!(cap.a>0.)){fail(err+b,30+i);return;}
        D g=delta/(a+r);
        u=u-g*c*px;v=v-g*c*py;w=w+g*cap;
        if(!(w.a>0.)){fail(err+b,50+i);return;}
        if(i)least=fmin(least,s.a-previous);
        previous=s.a-d.a;
        cosmin=fmin(cosmin,fmin(a.a/m.a,r.a/n.a));
        H[(t*11+i)*K+j]=save(px*px+py*py,j);
        X=px+(d-s)*(u/w);A=py+(d-s)*(v/w);
        m=n;
    }
    if(!isfinite(save(X,j))||!isfinite(save(A,j))){fail(err+b,70);return;}
    Y[2*t*K+j]=save(X,j);
    Y[(2*t+1)*K+j]=save(A,j);
    if(!j){
        quality[5*t]=least;quality[5*t+1]=cosmin;
        quality[5*t+2]=u.a/w.a;quality[5*t+3]=v.a/w.a;
        quality[5*t+4]=-previous;
    }
}

extern "C" __global__ void footprint(const double *H,int B,int K,int N,double *cover) {
    int q=tid(),i=q%11,b=q/11;
    if(b>=B)return;
    H+=((b*3*N)*11+i)*K;
    int at=0;
    double big=0.;
    for(int t=0;t<3*N;++t){
        double r=H[t*11*K];
        if(r>big){big=r;at=t;}
    }
    double h=sqrt(big);
    cover+=q*K;cover[0]=h;
    for(int j=1;j<K;++j)cover[j]=h>0.?.5*H[at*11*K+j]/h:0.;
}


// Meridional field boundary. Positive rays intersect the physical stop by a
// secant solve. Derivatives use the implicit slope, not differentiated iterations.
DEV int meridian(const double *z,int l,double angle,D y,int j,D *ys,bool partial,D *edges){
    D u=sin(angle),w=cos(angle),t=0.,m=1.;
    #pragma unroll 1
    for(int i=0;i<11;++i){
        D c=cur(z,i,j);
        D B=w-c*(y*u+t*w),C=c*(y*y+t*t)-t*2.,disc=B*B-c*C;
        if(!(disc.a>0.))return 310+i;
        D r=root(disc),h=B.a>=0.?C/(B+r):(B-r)/c;
        if(edges&&i)edges[i-1]=h*w;
        y=y+h*u;t=t+h*w;
        ys[i]=y;
        if(partial&&i==5)return 0;
        D my=-c*y,mz=1.-c*t;
        if(!(mz.a>0.&&(my*u+mz*w).a>0.))return 330+i;
        D n=index_after(z,i,l,j);
        D st=(m/n)*(u*mz-w*my),ct2=1.-st*st;
        if(!(ct2.a>0.))return 350+i;
        D ct=root(ct2);
        u=my*ct+mz*st;w=mz*ct-my*st;
        if(!(w.a>0.))return 370+i;
        m=n;t=t-gap(z,i,j);
        if(edges&&i==10)edges[10]=-t;
    }
    return 0;
}
DEV double angle14(){return 0.24434609527920614;}
DEV double angle98(){return 0.1710422666954443;}
extern "C" __global__ void edge_aux(const double *Z,const double *par,int B,int K,double *E,int *err){
    int q=tid(),j=q%K,t=q/K,b=t/6,id=t%6;
    if(b>=B)return;
    double h=(id/2-1)*angle14();
    D y=(id%2?1.:-1.)*(33.33*.5)-getk(par+(b*4+1)*K,j)*tan(h);
    D ys[11],edges[11];
    int e=meridian(Z+37*b,0,h,y,j,ys,false,edges);
    if(e){fail(err+b,e);return;}
    for(int i=0;i<11;++i)E[(t*11+i)*K+j]=save(edges[i],j);
}
DEV void which(int a,int &l,double &ang,int &sg){
    // slot 0 is the axial reference. Each other slot is one additional real ray.
    l=a<5?0:a<10?1:2;
    int s=a-l*5;
    ang=s==0?0.:s<=2?angle98():angle14();
    sg=(s%2)?-1:1;
}
extern "C" __global__ void ref_axis(const double *Z,int B,int K,double *A,int *err){
    int q=tid(),j=q%K,b=q/K;
    if(b>=B)return;
    D ref[11];
    int e=meridian(Z+37*b,0,0.,33.33*.5,j,ref,false,nullptr);
    if(e){fail(err+b,e);return;}
    for(int i=0;i<11;++i)A[(b*11+i)*K+j]=save(ab(ref[i]),j);
}
extern "C" __global__ void aim(const double *Z,const double *A,int B,int K,double *out,int *counts,int *err){
    int t=tid(),b=t/14;
    if(b>=B)return;
    int l,sg;double h;
    which(t%14+1,l,h,sg);
    double target=sg*A[(b*11+5)*K];
    const double *z=Z+37*b;
    double a=1.,c=0.,e=0.,d=1.,n=1.;
    for(int i=0;i<5;++i){
        double m=index_after(z,i,l,0).a;
        double p=(m-n)*.01*z[i];
        c-=a*p;d-=e*p;
        double gap0=gap(z,i,0).a/m;
        a+=gap0*c;e+=gap0*d;n=m;
    }
    if(!(fabs(a)>1e-6)){fail(err+b,390);return;}
    double y=(target-e*tan(h))/a,prev=0.,last=0.;
    for(int j=0;j<9;++j){
        D ys[11];
        atomicAdd(counts+b,1);
        int rc=meridian(z,l,h,y,0,ys,true,nullptr);
        if(rc){fail(err+b,rc);return;}
        double f=ys[5].a-target;
        if(fabs(f)<2e-11){out[t]=y;return;}
        if(j&&fabs(y-prev)>1e-14)a=(f-last)/(y-prev);
        if(!(fabs(a)>1e-8)){fail(err+b,391);return;}
        prev=y;last=f;y-=f/a;
    }
    fail(err+b,392);
}
extern "C" __global__ void aim_real(const double *Z,const double *A,const double *launch,
                    int B,int K,double *Y,int *err){
    int L=K+(K>1),q=tid(),j=q%L,t=q/L,b=t/14;
    if(b>=B)return;
    int l,sg;double h;
    which(t%14+1,l,h,sg);
    D ys[11];
    int rc=meridian(Z+37*b,l,h,D(launch[t],j==K),j,ys,false,nullptr);
    if(rc){fail(err+b,rc);return;}
    if(!(fabs(ys[5].a-sg*A[(b*11+5)*K])<3e-11)){fail(err+b,393);return;}
    if(j==K&&!(fabs(ys[5].d)>1e-7)){fail(err+b,394);return;}
    for(int i=0;i<11;++i)Y[(t*11+i)*L+j]=save(ys[i],j);
}
extern "C" __global__ void envelope(const double *A,const double *Y,int B,int K,double buffer,double *cover){
    int L=K+(K>1),q=tid(),j=q%K,t=q/K,b=t/11,i=t%11;
    if(b>=B)return;
    D big=getk(A+t*K,j);
    for(int a=1;a<=14;++a){
        const double *data=Y+(14*b+a-1)*11*L;
        D v=getk(data+i*L,j);
        if(fabs(v.a)>big.a+3e-11){
            if(j>0){
                int l,sg;double h;which(a,l,h,sg);
                double dy=(sg*A[(b*11+5)*K+j]-data[5*L+j])/data[5*L+K];
                v.d+=data[i*L+K]*dy;
            }
            big=ab(v);
        }
    }
    // cover may already include a larger entrance-pupil reference. Write
    // the mechanical envelope separately before taking their max.
    cover[q]=save(big,j)*buffer;
}


// Thickness, manufacturing, field distortion and common-centroid residuals.
// No clipping of the submitted design or removal of lost rays.
DEV D sag(D c,D q,bool extend){
    D u=c*q;
    double t=extend?fmin(.957,fmax(-.957,u.a)):u.a;
    double w=sqrt(1.-t*t);
    if(extend){
        double B=1./(w*(1.+w)),A=t/(1.+w)+B*(u.a-t);
        return D(q.a*A,q.d*A+u.d*q.a*B);
    }
    return c*q*q/(1.+root(1.-u*u));
}
DEV int groupid(int i){return i<=1?0:i<=4?1:i==5?2:i<=8?3:4;}
DEV D lesser(D a,D b){return a.a<b.a?a:b;}
extern "C" __global__ void slacks(const double *Z,const double *p,const double *clear,const double *rim,
                 const double *Y,int B,int K,int N,int nc,int use_aim,double *out,int *err){
    int idx=tid(),j=idx%K,b=idx/K;
    if(b>=B)return;
    if(err[b])return;
    const double *z=Z+37*b;
    const double margin=p[0],buff=p[1],sign=p[2],center=p[3],edge=p[4],dist=p[5];
    const int pivot=int(p[6]);
    D q[11],c[11],d[11],r[11],rows[48];
    int ids[5]={0,2,5,6,9};
    for(int i=0;i<11;++i){
        int offset=(b*11+i)*K;
        D a=getk(clear+offset,j);
        if(use_aim&&rim[offset]>a.a)a=getk(rim+offset,j);
        q[i]=a*(1.+buff);c[i]=cur(z,i,j);d[i]=gap(z,i,j);
        if(!(fabs(c[i].a*q[i].a)<1.)){fail(err+b,200+i);return;}
        r[i]=sag(c[i],q[i],false);
        int k=groupid(i);
        if(q[ids[k]].a<q[i].a)ids[k]=i;
    }
    int t=0;
    for(int i=0;i<10;++i){
        D h=lesser(q[i],q[i+1]);
        D a=sag(c[i+1],h,false)-sag(c[i],h,false);
        D w=a.a<0.?a:D(0.),g=r[i+1]-r[i];
        if(g.a<w.a)w=g;
        rows[t++]=d[i]+w-margin;
    }
    rows[t++]=get(z,18,j)-3.1;
    rows[t++]=get(z,pivot,j)*sign-.10001;
    if(p[7]){
        for(int i=0;i<10;++i){
            int u=ids[groupid(i)],v=ids[groupid(i+1)];
            D h=i==4?q[u]:i==5?q[v]:lesser(q[u],q[v]);
            D g=sag(c[i+1],h,true)-sag(c[i],h,true);
            rows[t++]=d[i]+(g.a<0.?g:D(0.))-margin;
        }
        for(int i=0;i<11;++i)if(i!=5){
            D a=c[i]*q[ids[groupid(i)]];
            rows[t++]=10.*(.957-(a.a==0.?D(0.):ab(a)));
        }
    }
    if(center)for(int i=0;i<11;++i)if(medium(i)>=0)rows[t++]=d[i]-center;
    if(edge)for(int i=0;i<11;++i)if(medium(i)>=0){
        rows[i]=rows[i]-(edge-margin);
        if(p[7])rows[12+i]=rows[12+i]-(edge-margin);
    }
    if(dist)for(int sg=-1;sg<=1;sg+=2)for(int f=1;f<=2;++f){
        double target=p[9+f];
        rows[t++]=target*dist+sg*(getk(Y+(b*6*N+2*f+1)*K,j)-target);
    }
    if(t!=nc){fail(err+b,212);return;}
    for(int i=0;i<t;++i){
        double v=save(rows[i],j);
        if(!isfinite(v))fail(err+b,213);
        out[(b*nc+i)*K+j]=v;
    }
}

extern "C" __global__ void residual(const double *p,const double *Y,const double *w,const double *sq,
          const int *fields,const int *pick,int B,int K,int N,int main_n,int nr,int ns,int pencil,
          double *out,double *sm,int *err){
    int idx=tid(),j=idx%K,b=idx/K;
    if(b>=B||err[b])return;
    Y+=6*N*b*K+j;
    out+=nr*b*K+j;sm+=ns*b*K+j;
    const double beta=p[8],lat=p[9];
    auto at=[&](int l,int i,int k){return Y[((l*N+i)*2+k)*K];};
    int r=0;
    if(pencil){
        for(int l=0;l<3;++l)for(int i=0;i<7;++i)for(int k=0;k<2;++k)
            sm[(r++)*K]=(at(l,pick[i+3],k)-at(l,(i+2)/3,k))*(i?1./sqrt(27.):sqrt(2.)/sqrt(27.));
        if(beta>0.)for(int l=0;l<3;++l)for(int i=1;i<=2;++i){
            double mean=(at(0,i,1)+at(1,i,1)+at(2,i,1))/3.;
            sm[(r++)*K]=(at(l,i,1)-mean)*sqrt(beta/9.);
        }
        if(r!=ns){fail(err+b,221);return;}
    }
    if(main_n==0)return;
    r=0;
    double mu[3][3]={},mean[3];
    for(int l=0;l<3;++l)for(int i=3;i<main_n;++i){
        int f=fields[i-3];
        for(int k=0;k<2;++k)out[(r++)*K]=(at(l,i,k)-at(l,f,k))*sq[i-3];
        mu[l][f]+=at(l,i,1)*w[i-3];
    }
    for(int f=0;f<3;++f)mean[f]=(mu[0][f]+mu[1][f]+mu[2][f])/3.;
    if(beta>0.)for(int l=0;l<3;++l)for(int i=3;i<main_n;++i){
        out[(r++)*K]=at(l,i,0)*(sq[i-3]*sqrt(beta));
        out[(r++)*K]=(at(l,i,1)-mean[fields[i-3]])*(sq[i-3]*sqrt(beta));
    }
    if(lat>0.)for(int f=1;f<=2;++f)for(int l=0;l<3;++l)
        out[(r++)*K]=(mu[l][f]-mean[f])*sqrt(lat/9.);
    if(r!=nr)fail(err+b,222);
}


// Exhaustive priced pair scores. One warp evaluates one front/rear material
// combination. Summing the squared sum avoids cancellation in a Gram expansion.
extern "C" __global__ void pair_metric(const double *A,const double *B,const double *pa,const double *pb,
                 int m,int n,int k,double *out){
    int q=tid(),index=q/32,lane=q%32;
    if(index>=m*n)return;
    int i=index/n,j=index%n;
    double s=0.;
    for(int t=lane;t<k;t+=32){
        double a=A[i*k+t]+B[j*k+t];
        s+=a*a;
    }
    #pragma unroll
    for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
    if(!lane)out[index]=s+pa[i]+pb[j];
}


// Exact in the shared plane shift while the exit bundles remain fixed.
// One thread per field. The reduced disk merges sagittal reflections and
// rotations on axis, therefore only the meridional centroid survives.
extern "C" __global__ void focus_quadratics(const double *Y,const double *Q,const int *idx,
                 const double *weight,int N,int K,double *out,const int *error){
    int f=tid();
    if(f>=3||error[0])return;
    double mean=0.,rate=0.;
    for(int k=0;k<3;++k)for(int i=3;i<N;++i)if(idx[i-3]==f){
        int t=N*k+i;
        mean+=weight[i-3]*Y[(2*t+1)*K]/3.;
        rate+=weight[i-3]*Q[5*t+3]/3.;
    }
    double native[3]={},poly[3]={};
    for(int k=0;k<3;++k)for(int i=3;i<N;++i)if(idx[i-3]==f){
        int t=N*k+i,c=N*k+f;
        for(int j=0;j<2;++j){
            double wt=weight[i-3]/3.;
            double x=Y[(2*t+j)*K],v=Q[5*t+2+j];
            double a=v-Q[5*c+2+j],b=x-Y[(2*c+j)*K];
            double e=v-(j?rate:0.),g=x-(j?mean:0.);
            native[0]+=wt*a*a;native[1]+=wt*a*b;native[2]+=wt*b*b;
            poly[0]+=wt*e*e;poly[1]+=wt*e*g;poly[2]+=wt*g*g;
        }
    }
    // All three threads occupy the first warp. Fixed, deterministic order.
    #pragma unroll
    for(int j=0;j<3;++j){
        double v=native[j];
        double a=__shfl_sync(7u,v,1),b=__shfl_sync(7u,v,2);
        if(f==0)out[j]=(v+a+b)/3.;
        out[3*(1+f)+j]=poly[j];
    }
}

