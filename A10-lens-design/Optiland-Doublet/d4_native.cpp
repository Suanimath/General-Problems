// Aimed polychromatic doublet, common least-squares sensor eliminated.
// Separate physical intersections from vertex-plane bookkeeping.  No
// tolerance for an external front stop.  For plane-on-vertex charts a
// negative sag at the first surface is rejected, even during screening.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <cstring>
namespace d4 {
using std::max;using std::min;using std::abs;using std::sqrt;
constexpr int NC=25;
struct Ray {double x,y,l,m,n;};
struct Cap {double x,y,z,nx,ny,nz,ci,ct,s;};
struct Drift {double x,y,l,m,n;};
inline bool hit(Ray a,double c,Cap& q) {
    double s=a.x*a.x+a.y*a.y,t=a.n-c*(a.x*a.l+a.y*a.m);
    double h=t*t-c*c*s;
    if(!(h>1.e-10 && t>0.))return false;
    q.ci=sqrt(h);q.s=c*s/(t+q.ci);
    q.x=a.x+q.s*a.l;q.y=a.y+q.s*a.m;q.z=q.s*a.n;
    q.nx=-c*q.x;q.ny=-c*q.y;q.nz=1.-c*q.z;
    return q.nz>1.e-6;
}
inline bool refract(Ray a,const double eta,Cap& q,Ray& b) {
    const double h=1.-eta*eta*(1.-q.ci*q.ci);
    if(!(h>1.e-10))return false;
    q.ct=sqrt(h);
    double w=q.ct-eta*q.ci;
    b.l=eta*a.l+w*q.nx;b.m=eta*a.m+w*q.ny;b.n=eta*a.n+w*q.nz;
    return b.n>.012;
}
inline void impact(Drift& u,const Ray& a,const Cap& q) {
    double x=u.x+q.s*u.l,y=u.y+q.s*u.m,z=q.s*u.n;
    double t=(x*q.nx+y*q.ny+z*q.nz)/q.ci;
    u.x=x-t*a.l;u.y=y-t*a.m;
}
inline void slope(Drift& u,const Ray& a,const Ray& b,const Cap& q,double c,double eta,double d) {
    impact(u,a,q);
    double z=-(u.x*q.nx+u.y*q.ny)/q.nz;
    double w=(q.ct-eta*q.ci)*c;
    double l=eta*u.l-w*u.x,m=eta*u.m-w*u.y,n=eta*u.n-w*z;
    double t=(l*b.l+m*b.m+n*b.n)/q.ct;
    u.l=l-t*q.nx;u.m=m-t*q.ny;u.n=n-t*q.nz;

    u.x+=d*u.l-((z+d*u.n)/b.n)*b.l;
    u.y+=d*u.m-((z+d*u.n)/b.n)*b.m;
}
inline double sag(double c,double r) {
    return c*r*r/(1.+sqrt(max(1.e-12,1.-r*r*c*c)));
}
struct Path {
    double c[4],d[4],N[3][5],a[3],b[3],A,C,F,fc,stop,frac;
    int slot,cut;
    bool init(const double*z,const double*G,int s) {
        if(!((s>=0 && s<=4)||s==10||s==11))return false;
        slot=s;cut=s==10?0:(s==11?4:(s==4?2:s));F=100.+z[8];
        frac=slot==4?z[7]:1.;
        if(!(F>95.&&F<105.)||frac<0.||frac>1.)return false;
        for(int i=0;i<3;i++){
            c[i]=.01*z[i];d[i]=z[i+3]*10.;
            if(!(abs(c[i])<1.&&d[i]>=0.&&d[i]<5.e4))return false;
            N[i][0]=N[i][2]=N[i][4]=1.;N[i][1]=G[i];N[i][3]=G[3+i];
        }
        if(slot==10&&c[0]<0.)return false;
        fc=0.;
        for(int k:{1,0,2}){
            double h=1.,y=0.,u=0.,v=1.;
            for(int i=0;i<4;i++){
                if(i==cut&&slot!=4){a[k]=h;b[k]=y;}
                if(i==3&&k==1){
                    A=h;C=u;
                    if(!(A>.1&&A<200.))return false;
                    c[3]=(C+1./F)/((1.-N[1][3])*A);
                    d[3]=0.;
                    if(slot==11&&c[3]>0.)return false;
                }
                double p=c[i]*(N[k][i+1]-N[k][i]);
                u-=p*h;v-=p*y;
                double g=d[i]/N[k][i+1];
                if(slot==4&&i==1){
                    a[k]=h+frac*g*u;b[k]=y+frac*g*v;
                }
                if(i==3&&slot==11){a[k]=h;b[k]=y;}
                h+=g*u;y+=g*v;
            }

            if(!(abs(a[k])>.03&&abs(u)>1.e-8))return false;
            if(k!=1)fc+=(k==0?-1.:1.)*h/u;
        }
        stop=6.25*abs(a[1]);return true;
    }
    // Aim at the actual vertex-connected cap with a 2x2 Newton solve.
    bool aim(int w,double px,double py,double si,double co,double &ox,double &oy,double &err)const{
        const double tan=si/co;
        if(cut==0){
            if(slot!=10&&abs(c[0])*stop>=1.)return false;
            ox=px;oy=py-(slot==10?0.:sag(c[0],std::hypot(px,py))*tan);
            err=0.;return true;
        }
        ox=px/a[w];oy=(py-b[w]*tan)/a[w];
        for(int j=0;j<8;j++){
            Ray q{ox,oy,0.,si,co};
            Drift dx{1.,0.,0.,0.,0.},dy{0.,1.,0.,0.,0.};
            for(int i=0;i<cut;i++){
                Ray o{};Cap p;
                double eta=N[w][i]/N[w][i+1];
                if(!hit(q,c[i],p)||!refract(q,eta,p,o))return false;
                double t=(d[i]*(i==1?frac:1.)-p.z)/o.n;
                slope(dx,q,o,p,c[i],eta,t);
                slope(dy,q,o,p,c[i],eta,t);
                o.x=p.x+t*o.l;o.y=p.y+t*o.m;q=o;
            }
            if(slot<4){
                Cap p;if(!hit(q,c[cut],p))return false;
                impact(dx,q,p);impact(dy,q,p);
                q.x=p.x;q.y=p.y;
            }
            double x=px-q.x,y=py-q.y;err=max(abs(x),abs(y));
            if(err<4.e-13)return true;
            double det=dx.x*dy.y-dx.y*dy.x;
            if(!(abs(det)>1.e-9))return false;
            ox+=(dy.y*x-dy.x*y)/det;
            oy+=(dx.x*y-dx.y*x)/det;
        }
        return false;
    }
};


int trace(const double*z,const double*G,const double*P,int n,int slot,double e,double amin,double *out,double*info,double *work,bool fixed=false) {
    Path l;
    if(!l.init(z,G,slot))return -1;
    auto c=l.c;auto d=l.d;
    const int m=18*n;
    const double ref=l.F*l.A;
    double r[4]={},cl=1.,walk=1.e99,miss=0.;
    double cc[2],dd[2],tan[2],ab=0.,bb=0.;
    for(int f=0;f<3;f++){
        double ang=.02617993877991494365*f;
        double si=sin(ang),co=cos(ang);if(f)tan[f-1]=si/co;
        double my=0.,mv=0.;
        int start=f*6*n;
        for(int k=0;k<3;k++)for(int j=0;j<n;j++){
            double ox,oy,err;
            if(!l.aim(k,P[3*j]*l.stop,P[3*j+1]*l.stop,si,co,ox,oy,err))return -2;
            miss=max(miss,err);
            double prev=slot==10?0.:50./co;
            Ray q{ox,oy,0.,si,co};
            for(int i=0;i<4;i++){
                Cap p;Ray b{};
                if(!hit(q,c[i],p)||!refract(q,l.N[k][i]/l.N[k][i+1],p,b))return -3;
                // Actual distance between the last hit (or physical stop)
                // and this cap. A signed vertex-plane extrapolation alone
                // is not a negative physical propagation.
                double flight=prev+p.s;
                if(!i&&flight<0.)return -4;
                walk=min(walk,flight);
                cl=min(cl,min(p.ci,p.ct));
                r[i]=max(r[i],p.x*p.x+p.y*p.y);
                prev=(d[i]-p.z)/b.n;
                if(i==1&&slot==4){
                    walk=min(walk,(d[i]*l.frac-p.z)/b.n);
                    prev=(d[i]*(1.-l.frac))/b.n;
                }
                if(i==3&&slot==11)walk=min(walk,prev);
                double t=(d[i]-p.z)/b.n;
                b.x=p.x+t*b.l;b.y=p.y+t*b.m;q=b;
            }

            double a=q.l/q.n,b=q.m/q.n;
            int t=start+2*(k*n+j);
            out[t]=q.x+ref*a;out[t+1]=q.y+ref*b;
            work[t]=a;work[t+1]=b;
            if(f&&k==1&&j==0){cc[f-1]=out[t+1];dd[f-1]=b;}
            my+=out[t+1]*P[3*j+2]/3.;mv+=b*P[3*j+2]/3.;
        }
        for(int j=0;j<n;j++){
            const double s=sqrt(P[3*j+2])/.060;
            for(int k=0;k<3;k++){
                int t=start+2*(k*n+j);
                out[t]*=s;out[t+1]=(out[t+1]-my)*s;
                work[t]*=s;work[t+1]=(work[t+1]-mv)*s;
                ab+=out[t]*work[t]+out[t+1]*work[t+1];
                bb+=work[t]*work[t]+work[t+1]*work[t+1];
            }
        }
    }
    if(!(bb>1.e-16))return -5;
    const double df=fixed?.1*z[6]:-ab/bb;
    d[3]=ref+df;
    for(int i=0;i<m;i++)out[i]+=df*work[i];
    double *g=out+m;std::fill_n(g,NC,1.);
    for(int i=0;i<2;i++){
        double a=(cc[i]+dd[i]*df)/(l.F*tan[i])-1.;
        g[2*i]=.005-a-e*.0001;g[2*i+1]=.005+a-e*.0001;
    }
    g[4]=.1-e*.1-max(l.fc,-l.fc);
    g[5]=d[3]-60.-e;
    g[6]=l.F-99.-e;
    g[7]=101.-e-l.F;
    double rad[2],bl[4];int u=8;
    for(int i=0;i<2;i++){
        int j=2*i;
        double h=sqrt(max(r[j],r[j+1]))*1.001+.1*e;
        bl[j]=bl[j+1]=rad[i]=h;
        g[u++]=d[j]-2.-e;
        g[u++]=d[j]+sag(c[j+1],h)-sag(c[j],h)-1.-e;
        g[u++]=.99999-h*max(abs(c[j]),abs(c[j+1]));

        double n=G[3*i+1],v=(n-1.)/(G[3*i]-G[3*i+2]);
        double w=(G[4-3*i]-1.)/(G[3-3*i]-G[5-3*i]);
        double phi=(n-1.)*(c[j]-c[j+1]+d[j]*(n-1.)*c[j]*c[j+1]/n);
        g[u++]=(v==w?-1.:(v>w?phi:-phi))-e*1.e-4;
        if(info)info[14+i]=phi;
    }
    double h=min(rad[0],rad[1]);
    g[16]=d[1]-e;
    g[17]=d[1]+sag(c[2],h)-sag(c[1],h)-e;
    if(slot==4){
        g[18]=l.frac*d[1]-max(0.,sag(c[1],min(rad[0],l.stop)))-e;
        g[19]=(1.-l.frac)*d[1]+min(0.,sag(c[2],min(rad[1],l.stop)))-e;
    }else if(slot==10)g[18]=c[0];else if(slot==11)g[19]=-c[3];
    g[20]=l.A-amin;
    g[21]=min(1.,walk);
    g[22]=cl-.001;
    // Check non-adjacent caps over their common mechanical radius.
    double extra=1.e10;
    for(int i=0;i<2;i++){
        double len=d[i];
        for(int j=i+2;j<4;j++){
            len+=d[j-1];double b=min(bl[i],bl[j]);
            extra=min(extra,len+sag(c[j],b)-sag(c[i],b));
        }
    }
    g[23]=extra-e;
    g[24]=d[3]-max(0.,sag(c[3],rad[1]))-e;
    if(info){
        for(int i=0;i<4;i++){info[i]=c[i];info[i+4]=d[i];info[22+i]=sqrt(r[i]);}
        info[8]=l.stop;info[9]=l.F;info[10]=l.fc;info[11]=l.frac;info[12]=rad[0];info[13]=rad[1];
        info[16]=l.A;info[17]=l.C;info[18]=cl;info[19]=walk;info[20]=miss;info[21]=df;
    }
    return 1;
}

extern "C" int d4_trace(const double*z,const double*G,const double*P,int n,int slot,double e,double amin,double *out,double*info,int fixed){
    std::vector<double> buf(18*n);
    return trace(z,G,P,n,slot,e,amin,out,info,buf.data(),fixed!=0);
}
}


namespace d4 {
using std::copy_n;
constexpr int NZ=8;
constexpr double weight[NC]={130.,130.,130.,130.,1.2,.12,2.,2.,.5,.5,10.,250.,.5,.5,10.,250.,.5,.5,3.,3.,15.,.25,1.,.5,.12};
inline double dot(const double* a,const double*b,int n){double s=0.;for(int k=0;k<n;k++)s+=a[k]*b[k];return s;}
inline double cost(const double*y,int m,double mu) {
    double r=0.;
    for(int i=0;i<NC;i++)if(y[m+i]<0.){double z=y[m+i]*weight[i];r+=z*z;}
    return dot(y,y,m)+mu*mu*r;
}
inline bool solve(double H[NZ][NZ],double* d,int p) {
    for(int i=0;i<p;i++){
        for(int j=0;j<=i;j++){
            double a=H[i][j]-dot(H[i],H[j],j);
            if(j<i)H[i][j]=a/H[j][j];
            else if(!(a>0.))return false;
            else H[i][i]=sqrt(a);
        }
        d[i]=(d[i]-dot(H[i],d,i))/H[i][i];
    }
    for(int i=p-1;i>=0;i--){
        for(int j=i+1;j<p;j++)d[i]-=H[j][i]*d[j];
        d[i]/=H[i][i];
    }
    return true;
}
// Finite set dual search for the squared-hinge subproblem. Add an inactive
// violated row or delete a row with wrong-sign price. Keep accepted trials
// only if the nonlinear optical merit improves and all rays can be traced.
inline bool step(const double H[NZ][NZ],const double*g,const double*A,const double*s,
                 double mu,double lm,int p,double*d){
    bool active[NC]={};double old=1.e99;bool got=false;
    for(int k=0;k<24;k++){
        double K[NZ][NZ]={},t[NZ]={};
        for(int i=0;i<p;i++){
            t[i]=-g[i];
            for(int j=0;j<=i;j++)K[i][j]=H[i][j];
            K[i][i]+=lm*lm;
        }
        for(int j=0;j<NC;j++)if(active[j]){
            const double*q=A+j*NZ;
            double b=weight[j]*mu;b*=b;
            for(int i=0;i<p;i++){
                t[i]-=b*s[j]*q[i];
                for(int l=0;l<=i;l++)K[i][l]+=b*q[i]*q[l];
            }
        }

        if(!solve(K,t,p))return got;
        double gap=2.e-12,phi=lm*lm*dot(t,t,p)+2.*dot(g,t,p);
        int edge=-1;
        for(int i=0;i<p;i++)phi+=t[i]*dot(t,H[i],p);
        for(int a=0;a<NC;a++){
            double v=weight[a]*(s[a]+dot(A+NZ*a,t,p));
            if(v<0.)phi+=mu*mu*v*v;
            v=active[a]?v:-v;
            if(v>gap){gap=v;edge=a;}
        }
        if(phi<old){old=phi;copy_n(t,p,d);got=true;}
        if(edge<0)return got;
        active[edge]=!active[edge];
    }
    return got;
}
struct Buffer {
    int m;std::vector<double> data;
    double *work,*y,*tmp,*D[NZ];
    Buffer(int n):m(18*n),data((18*n+NC)*(NZ+3)){
        work=data.data();y=work+m+NC;tmp=y+m+NC;
        for(int j=0;j<NZ;j++)D[j]=tmp+(m+NC)*(j+1);
    }
};
double local(double*x,const double*G,const double*P,int n,int slot,
            double eps,double amin,int steps,double mu,double damp,double limit,int mode,Buffer&w,double*out) {
    int m=w.m,p=6,cols[NZ]={0,1,2,3,4,5};
    if(slot==4)cols[p++]=7;
    if(mode&1)cols[p++]=8;
    const double scale[9]={1.,1.,1.,4.,1.,3.,.1,.25,.6};
    int calls=0,accepts=0,reject=0;
    double *y=w.y,*tmp=w.tmp;bool update=true;
    auto call=[&](const double*t,double*z,double*result=nullptr){
        calls++;return trace(t,G,P,n,slot,eps,amin,z,result,w.work)>0;
    };
    std::fill_n(out,32,0.);
    if(!call(x,y)){out[30]=calls;return 1.e20;}
    double val=cost(y,m,mu);
    double H[NZ][NZ]={},g[NZ],A[NC*NZ];
    int iter=0;
    for(;iter<steps;iter++){
        if(update){
            bool bad=false;
            for(int i=0;i<p;i++){
                int j=cols[i];
                double h=(mode&2)?1.e-6:1.5e-7;bool both=(mode&2);
                double t[9];copy_n(x,9,t);
                t[j]=x[j]+h*scale[j];

                double *d=w.D[i];
                if(!call(t,d)){
                    h=-h;t[j]=x[j]+h*scale[j];
                    if(!call(t,d)){bad=true;break;}
                    both=false;
                }
                if(both){t[j]=x[j]-h*scale[j];both=call(t,tmp);}
                double inv=1./(both?2.*h:h);
                const double* base=both?tmp:y;
                for(int k=0;k<m+NC;k++)d[k]=(d[k]-base[k])*inv;
                g[i]=dot(y,d,m);
                for(int k=0;k<=i;k++)H[i][k]=H[k][i]=dot(d,w.D[k],m);
                for(int k=0;k<NC;k++)A[k*NZ+i]=d[k+m];
            }
            if(bad)break;
        }
        double d[NZ]={};bool ok=false;double longest=0.;
        for(int pass=0;pass<10;pass++){
            ok=step(H,g,A,y+m,mu,damp,p,d);
            longest=0.;
            for(int j=0;j<p;j++)longest=max(longest,abs(d[j]));
            if(ok && longest<=limit*1.02)break;
            damp*=ok?std::clamp(sqrt(longest/limit),1.42,12.):8.;
        }
        if(!ok||longest<2.e-10)break;
        double t[9];copy_n(x,9,t);
        const double ratio=min(1.,limit/longest);
        for(int j=0;j<p;j++)t[cols[j]]+=ratio*d[j]*scale[cols[j]];
        t[3]=max(t[3],.2+eps*.1);t[4]=max(t[4],eps*.1);t[5]=max(t[5],.2+eps*.1);
        t[7]=std::clamp(t[7],0.,1.);
        t[8]=std::clamp(t[8],-1.+eps,1.-eps);
        if(slot==10)t[0]=max(t[0],1.e-7);
        double next=call(t,tmp)?cost(tmp,m,mu):1.e30;
        update=next<val;
        if(update){
            double improvement=val-next;
            copy_n(t,9,x);std::swap(y,tmp);
            val=next;accepts++;reject=0;damp=max(1.e-6,damp*.44);
            if(!(mode&4)&&improvement<1.e-14)break;
        }else{++reject;damp*=4.;if(reject>16||damp>1.e8)break;}
    }

    if(!call(x,y,out))return 1.e20;
    x[6]=10.*out[21];
    out[26]=dot(y,y,m);out[27]=*std::min_element(y+m,y+m+NC);
    out[28]=accepts;out[29]=iter;out[30]=calls;out[31]=damp;
    return val;
}
extern "C" void d4_batch(double*x,const double*g,const int*slot,const double*p,int b,int n,
        int steps,double eps,double amin,double mu,double damp,double limit,int mode,double*info,double*score){
    Buffer w(n);
    for(int i=0;i<b;i++){
        score[i]=local(x+9*i,g+6*i,p,n,slot[i],eps,amin,steps,mu,damp,limit,mode,w,info+32*i);
    }
}
}

