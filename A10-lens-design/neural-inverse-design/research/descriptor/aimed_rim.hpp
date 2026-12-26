// Meridional clear apertures at the boundary of the real mechanical stop.
// Input coordinates are (100*curvature, gaps, sensor, d/C/F indices).
// Derivatives include the implicit change of the launched ray with prescription.
namespace meridian {
template<int N> using V=Jet<N>;
template<int N> V<N> val(double v,int idx=-1,double step=1.){
    V<N> a;a[0]=v;
    if constexpr(N>1){if(idx>=0)a[idx+1]=step;}
    return a;
}
template<int N> V<N> operator*(const V<N>& a,const V<N>& b){
    V<N> t;t[0]=a.val()*b.val();
    for(int j=1;j<N;++j)t[j]=a.a[j]*b.val()+a.val()*b.a[j];
    return t;
}
template<int N> V<N> operator/(const V<N>& a,const V<N>& b){
    V<N> t;t[0]=a.val()/b.val();double inv=1./b.val();
    for(int j=1;j<N;++j)t[j]=(a.a[j]-t.val()*b.a[j])*inv;
    return t;
}
template<int N> V<N> positive_root(const V<N>& a){
    V<N> t;t[0]=std::sqrt(a.val());double inv=.5/t[0];
    for(int j=1;j<N;++j)t[j]=a.a[j]*inv;
    return t;
}
constexpr int curvature[]={0,1,2,3,4,-1,5,6,7,8,9};
constexpr int gap[]={10,11,12,13,-1,-1,14,15,16,17,18};
constexpr int glass[]={0,-1,1,2,-1,-1,3,4,-1,5,-1};
inline double fixed_d(int i){return i==4?14.2530593:12.4281291;}
template<int N> int ray(const double* z,int l,double angle,double y0,V<N>* Y,bool partial,V<N>* edges=nullptr){
    using J=V<N>;
    J y=val<N>(y0,37),u=val<N>(std::sin(angle)),w=val<N>(std::cos(angle));
    J t,one=val<N>(1.),n=one;
    for(int i=0;i<11;++i){
        const int id=curvature[i],j=glass[i]<0?-1:19+6*l+glass[i];
        const J c=id<0?J():val<N>(z[id]*.01,id,.01);
        const J B=w-c*(y*u+t*w),C=c*(y*y+t*t)-t*2.;
        const J disc=B*B-c*C;
        if(!(disc.val()>0.))return 310+i;
        const J root=positive_root(disc);
        J h=B.val()>=0.?C/(B+root):(B-root)/c;
        if(edges && i>0)edges[i-1]=h*w;
        y=y+h*u;t=t+h*w;
        Y[i]=y;
        if(partial && i==5)return 0;
        J my=c*y*(-1.),mz=one-c*t;
        if(!(mz.val()>0. && (my*u+mz*w).val()>0.))return 330+i;
        const J next=j<0?one:val<N>(z[j],j);
        J st=(n/next)*(u*mz-w*my),ct2=one-st*st;
        if(!(ct2.val()>0.))return 350+i;
        J ct=positive_root(ct2);
        u=my*ct+mz*st;
        w=mz*ct-my*st;
        if(!(w.val()>0.))return 370+i;
        n=next;
        const int k=gap[i];
        t=t-val<N>(k<0?fixed_d(i):z[k],k);
        if(edges && i==10)edges[10]=t*(-1.);
    }
    return 0;
}
inline int launch(const double* z,int l,double angle,double target,double& y,int& cost){
    // Paraxial prediction and scalar secant corrections, ordinary rays only.
    double a=1.,b=0.,c=0.,d=1.,n=1.;
    for(int i=0;i<5;++i){
        double m=glass[i]<0?1.:z[19+6*l+glass[i]];
        double power=(m-n)*.01*z[curvature[i]];
        c-=a*power;d-=b*power;
        double h=(gap[i]<0?fixed_d(i):z[gap[i]])/m;
        a+=h*c;b+=h*d;n=m;
    }
    if(!(std::abs(a)>1.e-6))return 390;
    y=(target-b*std::tan(angle))/a;
    double prev=0.,last=0.;
    for(int j=0;j<9;++j){
        V<1> Y[11];++cost;
        int rc=ray(z,l,angle,y,Y,true);
        if(rc)return rc;
        double f=Y[5].val()-target;
        if(std::abs(f)<2.e-11)return 0;
        if(j && std::abs(y-prev)>1.e-14)a=(f-last)/(y-prev);
        if(!(std::abs(a)>1.e-8))return 391;
        prev=y;last=f;y-=f/a;
    }
    return 392;
}
template<int N> int aperture(const double* z,double* out,int* counter){
    constexpr int K=N==1?1:N-1;
    V<N> ref[11];
    ++counter[1];
    int rc=ray(z,0,0.,33.33*.5,ref,false);if(rc)return rc;
    double s=ref[5].val()>=0.?1.:-1.;
    V<N> radius=ref[5]*s;
    V<K> env[11];
    for(int i=0;i<11;++i){
        V<N> z0=ref[i]*(ref[i].val()<0.?-1.:1.);
        std::copy(z0.a,z0.a+K,env[i].a);
    }
    for(int l=0;l<3;++l)for(int j=0;j<3;++j)for(int side:{-1,1}){
        if(j==0 && (l==0||side<0))continue;
        const double h=(j==0?0.:j==1?9.8:14.)*(std::acos(-1.)/180.);
        double y=0.;
        rc=launch(z,l,h,side*radius.val(),y,counter[0]);if(rc)return rc;
        V<N> Y[11];++counter[1];
        rc=ray(z,l,h,y,Y,false);if(rc)return rc;
        if(!(std::abs(Y[5].val()-side*radius.val())<3.e-11))return 393;
        if constexpr(N>1){
            const double g=Y[5][K];
            if(!(std::abs(g)>1.e-7))return 394;
            // y0 solves y_stop(y0,z) = side * radius(z).
            for(int a=1;a<K;++a){
                const double dy=(side*radius[a]-Y[5][a])/g;
                for(int i=0;i<11;++i)Y[i][a]+=Y[i][K]*dy;
            }
        }
        for(int i=0;i<11;++i){
            const double v=std::abs(Y[i].val());
            if(v>env[i].val()+3.e-11){
                V<N> t=Y[i]*(Y[i].val()<0.?-1.:1.);
                std::copy(t.a,t.a+K,env[i].a);
            }
        }
    }
    for(int i=0;i<11;++i)env[i].put(out+i*K);
    return 0;
}
}
extern "C" int meridional_stop(int grad,const double* z,double* envelope,int* count){
    count[0]=count[1]=0;
    return grad?meridian::aperture<39>(z,envelope,count):meridian::aperture<1>(z,envelope,count);
}

namespace {
template<int W> int nominal_edges(const double* z,double* out){
    // d-line only, original six auxiliary rays. Keep one row per ray so the
    // caller can distinguish a unique minimum from a tie.
    V f,e,b,s;
    first_order(z,f,e,b,s);
    constexpr int D=W>1?38:1;
    int index=0;
    for(int j:{-1,0,1}){
        double h=j*(14.*std::acos(-1.)/180.);
        for(int k:{-1,1}){
            double launch=k*(.5*33.33)-e.a*std::tan(h);
            Jet<W> y[11],g[11];
            int rc=meridian::ray(z,0,h,launch,y,false,g);
            if(rc)return rc;
            for(int i=0;i<11;++i){
                double* t=out+index*D;
                std::copy(g[i].a,g[i].a+D,t);
                if constexpr(W>1){
                    for(int l=0;l<25;++l)t[l+1]-=g[i][38]*std::tan(h)*e.d[l];
                }
                ++index;
            }
        }
    }
    return 0;
}
}
extern "C" int dg_edges(int grad,const double* z,double* out){
    return grad?nominal_edges<39>(z,out):nominal_edges<1>(z,out);
}

