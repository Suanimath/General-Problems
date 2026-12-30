// Independent numerical implementation of parts of arXiv:2612.13732v1.
// The source article does not supply the bounds or an invertible power chart.
// No Optiland ranking is inferred from this calculation.
#include <array>
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>
#include <type_traits>
namespace hl {
constexpr int N=37,K=12,P=63,Y=29;
struct J{
    double a,b[N]{};
    J(double x=0.):a(x){}
    J operator+(const J &q)const{J y(a+q.a);for(int j=0;j<N;++j)y.b[j]=b[j]+q.b[j];return y;}
    J operator-(const J &q)const{J y(a-q.a);for(int j=0;j<N;++j)y.b[j]=b[j]-q.b[j];return y;}
    J operator*(const J &q)const{J y(a*q.a);for(int j=0;j<N;++j)y.b[j]=a*q.b[j]+q.a*b[j];return y;}
    J operator/(const J &q)const{J y(a/q.a);for(int j=0;j<N;++j)y.b[j]=(b[j]-y.a*q.b[j])/q.a;return y;}
};
inline double num(const J &v){return v.a;}
inline double num(double v){return v;}
inline J exponential(const J &v){J q(std::exp(v.a));for(int i=0;i<N;++i)q.b[i]=q.a*v.b[i];return q;}
inline double exponential(double v){return std::exp(v);}
constexpr double field=18.8*3.14159265358979323846/180.;
constexpr double M=1./.587/.587,F=1./.486/.486,C=1./.656/.656;
constexpr double fraction=(M-C)/(F-C);
// 37 entries for 6 elements: powers, thickness & air spaces incl sensor,
// then per-element d index and V, then the physical stop radius.
template<class T>
bool config(const T*x,int form,int mode,T*phys,T*meas){
    T n[3][13],frac[12],total=0.,H[5]={};
    T *c=phys,*t=phys+12;
    for(int l=0;l<3;l++){
        n[l][0]=1.;
        for(int j=0;j<6;j++){
            T d=T(1.675)+T(.225)*x[24+j],delta=(d-T(1.))/(T(54.)+T(34.)*x[30+j]);
            n[l][j*2+1]=d+delta*T(l==1?0.:(l==0?1.-fraction:-fraction));
            n[l][j*2+2]=1.;
        }
        for(int i=0;i<12;i++)phys[24+12*l+i]=n[l][i]/n[l][i+1];
    }
    for(int i=0;i<12;i++){
        frac[i]=form==0?exponential(T(3.)*x[i]):T(1.2)*x[i];
        total=total+frac[i];
        t[i]=i==11?T(40.)+T(25.)*x[i+12]:i%2?T(5.05)+T(4.95)*x[i+12]:T(3.75)+T(3.25)*x[i+12];
    }
    for(int i=0;i<12;++i){
        T q=form==0?frac[i]/total:frac[i]+(T(1.)-(form==1?total:T(0.)))/T(12.);
        c[i]=T(.02)*q/(n[1][i+1]-n[1][i]);
    }
    T A=1.,B=0.,p=0.,q=1.,a=0.,b=0.;
    for(int i=0;i<12;++i){
        T power=(n[1][i+1]-n[1][i])*c[i];
        p=p-A*power;q=q-B*power;
        if(i==5){a=A+p*t[i]*T(.5);b=B+q*t[i]*T(.5);}
        if(i<11){A=A+p*t[i]/n[1][i+1];B=B+q*t[i]/n[1][i+1];}
    }
    if(num(a)<=.02||num(p)>-1e-5)return false;
    T stop=T(5.25)+T(2.75)*x[36],r=stop/a,k=b/a;
    phys[60]=r;phys[61]=k;phys[62]=stop;
    T efl=T(-1.)/p,fnumber=efl/(T(2.)*r);
    meas[3]=efl;meas[4]=fnumber;meas[5]=r;meas[6]=k;meas[7]=efl*A;
    T edge=std::tan(field),h=r,z=T(0.)-k*edge,u=0.,v=edge,I=r*edge;
    for(int i=0;i<12;i++){
        T n0=n[1][i],n1=n[1][i+1],pow=(n1-n0)*c[i];
        T m=n0*(u+c[i]*h),l=n0*(v+c[i]*z);
        T un=(n0*u-pow*h)/n1,vn=(n0*v-pow*z)/n1;
        T d=h*(u/n0-un/n1);
        H[0]=H[0]+m*m*d;H[1]=H[1]+m*l*d;H[2]=H[2]+l*l*d;
        T pet=I*I*c[i]*(T(1.)/n0-T(1.)/n1);
        H[3]=H[3]+pet;
        // Algebraic cancellation in S5 if the marginal incidence vanishes.
        T ratio=h*(T(1.)/n0-T(1.)/n1)*(T(1.)/n0+T(1.)/n1);
        T sdiff=l*l*ratio-z*(I+h*l)*c[i]*(T(1.)/n0-T(1.)/n1);
        H[4]=H[4]-l*sdiff;
        u=un;v=vn;h=h+t[i]*u;z=z+t[i]*v;
    }
    for(int i=0;i<5;i++)meas[8+i]=H[i];
    meas[1]=H[1];meas[2]=H[2];
    T de=efl-T(50.),df=fnumber/T(4.)-T(1.);
    meas[13]=de*de*T(mode&1?20.:10.);
    meas[14]=mode&2?df*df*T(mode&1?2.:1.):T(0.);
    return true;
}
struct Ray{double x,y,u,v,w;};
struct Segment{Ray s;double dist,cosine,cosout;};
struct Out{double x,y,weight,xs,ys;};
struct Tap{double h2=-1.;int wave,index,surface;};
struct Grad{double g[P]{};};

constexpr double blur=.018;
struct Bundle{
    double p[P],width=0.,raycounts=0.,hits=0.,repeat=0.;
    Tap rim[6]; // largest intercept on either surface per element
    double slope[3]={0.,std::tan(.5*field),std::tan(field)};
    double w[3]={1.,std::cos(.5*field),std::cos(field)};
    double v[3]={0.,std::sin(.5*field),std::sin(field)};
    double launch[3];
    const double *qr;
    int nr;
    std::vector<Out> out;
    Bundle(const double*q,int n):qr(q),nr(n),out(9*n){}
    void setup(){
        for(auto &t:rim)t.h2=-1.;
        for(int f=0;f<3;f++)launch[f]=-slope[f]*p[61];
        width=1./(blur*p[62]*p[62]);
        raycounts=hits=repeat=0.;
    }
    template<bool tape>
    bool shoot(int j,Segment *seg,Out& b) {
        int l=j/nr%3,f=j/(3*nr),i0=j%nr;
        const double* eta=p+24+12*l;
        Ray r{qr[2*i0]*p[60],qr[2*i0+1]*p[60]+launch[f],0.,v[f],w[f]};
        double lag=1.e12,xs=0.,ys=0.,r2[12];
        for(int i=0;i<K;i++){
            const double c=p[i],e=eta[i],a=r.w-c*(r.x*r.u+r.y*r.v),h2=r.x*r.x+r.y*r.y;
            const double disc=a*a-c*c*h2,j2=1.+e*e*(disc-1.);
            if(!(disc>1e-14&&j2>1e-14&&a>0.)){hits+=i+1;return false;}
            double d=std::sqrt(disc),h=std::sqrt(j2),t=c*h2/(a+d);
            double X=r.x+t*r.u,Y0=r.y+t*r.v,Z=t*r.w;
            if(!(1.-c*Z>.00001&&lag+t>0.)){hits+=i+1;return false;}
            if(tape)seg[i]={r,t,d,h};
            else r2[i]=X*X+Y0*Y0;
            double g=h-e*d;
            r.u=e*r.u-g*c*X;r.v=e*r.v-g*c*Y0;r.w=e*r.w+g*(1.-c*Z);
            if(!(r.w>.00001)){hits+=i+1;return false;}
            lag=(p[12+i]-Z)/r.w;
            r.x=X+r.u*lag;r.y=Y0+r.v*lag;
            if(i==5){
                double st=.5*p[17]/r.w;
                xs=r.x-st*r.u;ys=r.y-st*r.v;
            }
        }
        hits+=K;
        if(lag<=0.)return false;
        if(tape)seg[12].s=r;
        else {
            for(int e=0;e<6;e++){
                int a=2*e+(r2[2*e]<r2[2*e+1]);
                if(r2[a]>rim[e].h2)rim[e]=Tap{r2[a],l,j,a};
            }
            double z=(xs*xs+ys*ys-p[62]*p[62])*width;
            b={r.x,r.y,z>42?0.:1./(1.+std::exp(z)),xs,ys};
        }
        return true;
    }
    // Pullback through the exact vector Snell law and the implicit sphere equation.
    void adjoint(int j,Grad &grad,double gx,double gy,double bw,int ri=-1,double br=0.) {
        int l=j/nr%3,f=j/(3*nr),i0=j%nr;
        double* g=grad.g;
        Segment S[K+1];Out& b=out[j];
        repeat++;
        if(!shoot<true>(j,S,b))return;
        double gu=0.,gv=0.,gw=0.;
        const double gq=-width*b.weight*(1.-b.weight)*bw;
        g[62]-=2.*(b.xs*b.xs+b.ys*b.ys)/p[62]*gq;
        for(int i=11;i>=0;i--){
            const double c=p[i],e=p[24+12*l+i];
            auto s=S[i];auto r=s.s,q=S[i+1].s;double t=s.dist,d=s.cosine,h=s.cosout;
            double X=r.x+r.u*t,Y0=r.y+r.v*t,Z=t*r.w;
            double nx=-c*X,ny=-c*Y0,nz=1.-c*Z;
            double ds=(p[12+i]-Z)/q.w;
            double gt=(q.u*gx+q.v*gy)/q.w;
            gu+=ds*gx;gv+=ds*gy;gw-=ds*gt;g[12+i]+=gt;
            if(i==5){
                double sx=2*b.xs*gq,sy=2*b.ys*gq,dt=(.5*p[17]-Z)/q.w;
                double gs=(q.u*sx+q.v*sy)/q.w;
                g[17]+=.5*gs;gt+=gs;
                gx+=sx;gy+=sy;gu+=dt*sx;gv+=dt*sy;gw-=dt*gs;
            }
            double ga=gu*nx+gv*ny+gw*nz,gd=ga*(e*e*d/h-e),a=h-e*d;
            g[24+12*l+i]+=gu*r.u+gv*r.v+gw*r.w+ga*(e*(d*d-1.)/h-d);
            double bx=a*gu+gd*r.u,by=a*gv+gd*r.v,bz=a*gw+gd*r.w;
            gx-=c*bx;gy-=c*by;double gz=-gt-c*bz;
            if(i==ri){gx+=2.*X*br;gy+=2.*Y0*br;}
            double root=(gx*r.u+gy*r.v+gz*r.w)/d;
            g[i]+=-(X*bx+Y0*by+Z*bz)+.5*root*(X*X+Y0*Y0+Z*Z);
            gx-=nx*root;gy-=ny*root;gz-=nz*root;
            gu=e*gu+gd*nx+gx*t;gv=e*gv+gd*ny+gy*t;gw=e*gw+gd*nz+gz*t;
        }
        g[60]+=gx*qr[2*i0]+gy*qr[2*i0+1];g[61]-=gy*slope[f];
    }
    double loss(double* y,Grad *gradient,int mode) {
        setup();
        const double inv=mode&1?10.:5.,inter=mode&1?2.:8.;
        double wt[9]{},mx[9]{},my[9]{},rr[9]{},total=0.,sum=0.,eq=0.,hard=0.;
        double weights[3]={1./9,1./9,1./9};
        if(mode&4){weights[0]=1./21;weights[1]=2./21;weights[2]=4./21;}
        y[24]=y[25]=y[26]=0.;
        for(int k=0;k<9;k++){
            for(int j=k*nr;j<(k+1)*nr;j++){
                Out &b=out[j];raycounts++;
                if(!shoot<false>(j,nullptr,b)){b={};continue;}
                wt[k]+=b.weight;mx[k]+=b.weight*b.x;my[k]+=b.weight*b.y;
                hard+=b.weight>=.5;
            }
            total+=wt[k];
            if(wt[k]<1.e-9){rr[k]=10.;}
            else{
                mx[k]/=wt[k];my[k]/=wt[k];
                double val=0.;
                for(int j=k*nr;j<(k+1)*nr;j++){
                    Out b=out[j];double x=b.x-mx[k],v=b.y-my[k];
                    val+=b.weight*(x*x+v*v);
                }
                rr[k]=std::sqrt(val/wt[k]+1e-24);
            }
            sum+=weights[k/3]*rr[k];eq+=rr[k]/9;
            y[24+k/3]+=rr[k]/3;
        }
        double rho=1.-total/(9*nr);
        y[15]=inv*std::max(0.,rho-.2);y[16]=0.;
        y[17]=sum;y[18]=eq;y[19]=rho;y[20]=1.-hard/(9*nr);
        y[21]=raycounts;y[22]=hits;
        if(gradient){
            double penalty=rho>.2?-inv/(9*nr):0.;
            for(int k=0;k<9;k++){
                if(wt[k]<1.e-9)continue;
                double a=weights[k/3]/(rr[k]*wt[k]);
                for(int j=k*nr;j<(k+1)*nr;j++){
                    Out b=out[j];if(b.weight==0.)continue;
                    double x=b.x-mx[k],v=b.y-my[k],u=a*b.weight;
                    double dw=penalty+.5*a*(x*x+v*v-rr[k]*rr[k]);
                    adjoint(j,*gradient,u*x,u*v,dw);
                }
            }
        }
        double min_gap=1e6;
        for(int i=1;i<11;i+=2){
            Tap z=rim[i/2].h2<rim[i/2+1].h2?rim[i/2]:rim[i/2+1];
            double q=z.h2,c=p[i],d=p[i+1],gap=p[12+i];
            if(q<=0.||d>=c){min_gap=std::min(min_gap,gap);continue;}
            double u=std::sqrt(std::max(1e-14,1.-c*c*q)),v=std::sqrt(std::max(1e-14,1.-d*d*q));
            double a=q/(1.+u),b=q/(1.+v);
            gap+=d*b-c*a;
            min_gap=std::min(min_gap,gap);
            double del=std::clamp(.1-gap,0.,.1);
            y[16]+=inter*del*del;
            if(gradient&&del>0.&&del<.1){
                double g=-2.*inter*del;
                gradient->g[12+i]+=g;gradient->g[i]-=g*a/u;gradient->g[i+1]+=g*b/v;
                adjoint(z.index,*gradient,0.,0.,0.,z.surface,g*.5*(d/v-c/u));
            }
        }
        y[23]=min_gap;y[27]=hits-y[22];y[28]=repeat;
        return y[0]=sum+y[13]+y[14]+y[15]+y[16];
    }
};
template<class T>
bool eval(Bundle& b,int form,int mode,const double*in,double*out,double*G){
    T X[N],ph[P],y[Y];
    for(int i=0;i<N;i++){X[i]=in[i];if constexpr(std::is_same_v<T,J>)X[i].b[i]=1.;}
    if(!config(X,form,mode,ph,y))return false;
    for(int j=0;j<P;j++)b.p[j]=num(ph[j]);
    for(int j=1;j<=14;j++)out[j]=num(y[j]);
    Grad gr;
    double V=b.loss(out,G?&gr:nullptr,mode);
    if constexpr(std::is_same_v<T,J>){
        for(int j=0;j<N;j++){
            double a=y[13].b[j]+y[14].b[j];
            for(int i=0;i<P;i++)a+=ph[i].b[j]*gr.g[i];
            G[j]=a;G[j+N]=y[1].b[j];G[j+2*N]=y[2].b[j];
            if(!std::isfinite(a))return false;
        }
    }
    return std::isfinite(V);
}
}
extern "C" int hlens(int form,int mode,int size,int nr,const double*q,const double*x,double*y,double*G){
    hl::Bundle b(q,nr);int ok=0;
    for(int i=0;i<size;i++,x+=hl::N,y+=hl::Y){
        bool f=G?hl::eval<hl::J>(b,form,mode,x,y,G):hl::eval<double>(b,form,mode,x,y,G);
        if(!f){
            for(int j=0;j<hl::Y;j++)y[j]=0.;
            y[0]=1.e8;y[19]=y[20]=1.;
            if(G)std::fill_n(G,3*hl::N,0.);
        }else ok++;
        if(G)G+=3*hl::N;
    }
    return ok;
}

