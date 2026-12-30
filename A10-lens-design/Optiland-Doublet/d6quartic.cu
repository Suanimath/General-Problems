// FP64 univariate Taylor algebra with coefficients derivative/k!.
// A first-surface tangent plane is fixed. No lens or pupil is virtual
// when checking the center and the final real-catalogue proposals.
#define QK extern "C" __global__
#define QD __device__ __forceinline__
#define QN __device__ __noinline__
struct QJ{
    double x,u,v,w,z;
    QD QJ(double a=0.,double b=0.,double c=0.,double d=0.,double e=0.)
       :x(a),u(b),v(c),w(d),z(e){}
};
static_assert(sizeof(QJ)==5*sizeof(double),"Taylor storage");
QD QJ operator+(QJ a,QJ b){return {a.x+b.x,a.u+b.u,a.v+b.v,a.w+b.w,a.z+b.z};}
QD QJ operator-(QJ a,QJ b){return {a.x-b.x,a.u-b.u,a.v-b.v,a.w-b.w,a.z-b.z};}
QD QJ operator-(QJ a){return {-a.x,-a.u,-a.v,-a.w,-a.z};}
QD QJ operator*(QJ a,QJ b){
    return {a.x*b.x,a.x*b.u+a.u*b.x,
       a.x*b.v+a.u*b.u+a.v*b.x,
       a.x*b.w+a.u*b.v+a.v*b.u+a.w*b.x,
       a.x*b.z+a.u*b.w+a.v*b.v+a.w*b.u+a.z*b.x};
}
QD QJ operator/(QJ a,QJ b){
    double x=a.x/b.x;
    double u=(a.u-x*b.u)/b.x;
    double v=(a.v-x*b.v-u*b.u)/b.x;
    double w=(a.w-x*b.w-u*b.v-v*b.u)/b.x;
    return {x,u,v,w,(a.z-x*b.z-u*b.w-v*b.v-w*b.u)/b.x};
}
QD QJ qRoot(QJ a){
    double x=sqrt(a.x),k=.5/x,u=a.u*k,v=(a.v-u*u)*k,w=(a.w-2.*v*u)*k;
    return {x,u,v,w,(a.z-2.*u*w-v*v)*k};
}
QD bool qFinite(QJ a){return isfinite(a.x+a.u+a.v+a.w+a.z);}
struct QLens{QJ c[4],d[4],n[6];};
struct QMeter{QJ a,b,c;};
struct QFit{double H[144],inverse[36],T[36],gradient[12],checks[8];};
static_assert(sizeof(QFit)==236*sizeof(double),"profile");
QD void qCoords(const double*g,double*y){
    const double d=g[1]-1.;
    y[0]=g[1]/.08;y[1]=(g[0]-g[2])/(.006*d);
    y[2]=(.3*g[0]-g[1]+.7*g[2])/(.00045*d);
}
// Shape departures are in the original medium chart. Apply the change
// of d index after the departures, so initial powers and reduced
// lengths are preserved exactly for a pure change in the material.
QN void qMake(const double*x,const double*glass,const double*dir,QLens&l){
    for(int k=0;k<2;k++){
        const double*g=glass+k*3,*m=dir+6+k*3;
        QJ a(g[1],.08*m[0]),u=a-1.;
        QJ v((g[0]-g[2])/(g[1]-1.),.006*m[1]);
        QJ w((.3*g[0]-g[1]+.7*g[2])/(g[1]-1.),.00045*m[2]);
        l.n[3*k]=a+u*(w+.7*v);
        l.n[3*k+1]=a;
        l.n[3*k+2]=a+u*(w-.3*v);
        // Keep value slots bit-identical to the supplied catalogue.
        for(int j=0;j<3;j++)l.n[3*k+j].x=g[j];
        for(int i=2*k;i<=2*k+1&&i<3;i++)l.c[i]=.01*QJ(x[i],dir[i])*(g[1]-1.)/u;
        int i=3+2*k;
        l.d[2*k]=10.*QJ(x[i],dir[i])*a/g[1];
    }
    l.d[1]=10.*QJ(x[4],dir[4]);
    QJ A(1.),C(0.);double f=100.+x[8];
    for(int j=0;j<3;j++){
        QJ a=l.n[j<2?1:4],n=(j==1?QJ(1.):a);
        C=C-A*l.c[j]*(j==1?1.-a:a-1.);
        A=A+C*l.d[j]/n;
    }
    l.c[3]=(C+1./f)/((1.-l.n[4])*A);
    l.d[3]=f*A;
}
// Direct Snell through the four vertex-connected caps. A zero
// first-plane-to-cap distance is allowed on the axial ray.
QN bool qRay(const QLens&l,int k,double si,double co,double px,double py,
             QJ&x,QJ&y,QJ&vx,QJ&vy){
    QJ a(0.),b(si),d(co),n0(1.);x=QJ(px);y=QJ(py);
    double previous=0.;
    #pragma unroll 1
    for(int j=0;j<4;j++){
        QJ c=l.c[j],n1=(j%2?QJ(1.):l.n[k+3*(j/2)]);
        QJ tau=n0/n1;
        QJ r=x*x+y*y,h=d-c*(x*a+y*b),ci2=h*h-c*c*r;
        QJ ct2=1.-tau*tau*(1.-ci2);
        if(!(h.x>0.&&ci2.x>0.&&ct2.x>0.))return false;
        QJ ci=qRoot(ci2),len=c*r/(h+ci),z=d*len;
        if(!(previous+len.x>=0.&&1.-c.x*z.x>0.))return false;
        x=x+a*len;y=y+b*len;
        QJ u=qRoot(ct2)-tau*ci;
        a=tau*a-u*c*x;b=tau*b-u*c*y;d=tau*d+u*(1.-c*z);
        if(!(d.x>0.))return false;
        QJ t=(l.d[j]-z)/d;
        x=x+t*a;y=y+t*b;previous=t.x;n0=n1;
    }
    vx=a/d;vy=b/d;
    return previous>=0.&&qFinite(x+y+vx+vy);
}
QD double qAll(double a){
    int t=threadIdx.x;
    __shared__ double m[4];
    for(int k=16;k;k/=2)a+=__shfl_xor_sync(0xffffffff,a,k);
    if(!(t&31))m[t/32]=a;
    __syncthreads();
    a=t%32<blockDim.x/32?m[t%32]:0.;
    __syncthreads();
    for(int k=16;k;k/=2)a+=__shfl_xor_sync(0xffffffff,a,k);
    return a;
}
QD QJ qReduce(QJ a){return QJ(qAll(a.x),qAll(a.u),qAll(a.v),qAll(a.w),qAll(a.z));}
// Polynomial of the defocus-dependent variance, one block per field.
QK void qBundle(const double*x,const double*glass,const double*traj,const double*P,int n,
           QMeter*normal,int*error,int varying){
    int r=blockIdx.x,f=blockIdx.y,t=threadIdx.x;
    if(varying){x+=9*r;glass+=6*r;}
    __shared__ double raw_lens[70]; QLens&l=*reinterpret_cast<QLens*>(raw_lens);
    if(!t)qMake(x,glass,traj+12*r,l);
    __syncthreads();
    double theta=.02617993877991494365*f,si=sin(theta),co=cos(theta);
    QJ a,b,c,mean,tilt;
    for(int p=t;p<3*n;p+=blockDim.x){
        int k=p/n,j=p%n;
        const double*q=P+3*j;double w=q[2]/3.;
        if(w==0.)continue;
        QJ h,v,u,s;
        if(!qRay(l,k,si,co,6.25*q[0],6.25*q[1],h,v,u,s)){atomicAdd(error,1);continue;}
        // A common offset leaves the centered moments invariant and
        // removes the field-height cancellation near zero residual.
        v=v-(100.+x[8])*si/co;
        mean=mean+w*v;tilt=tilt+w*s;
        a=a+w*(h*h+v*v);b=b+w*(h*u+v*s);c=c+w*(u*u+s*s);
    }
    mean=qReduce(mean);tilt=qReduce(tilt);
    a=qReduce(a)-mean*mean;b=qReduce(b)-mean*tilt;c=qReduce(c)-tilt*tilt;
    if(!t)normal[r*3+f]=QMeter{a,b,c};
}
QK void qObjective(const QMeter*in,int n,QJ*f,QJ*focus,int*bad){
    int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
    QJ a,b,c;
    for(int j=0;j<3;j++){
        auto v=in[3*i+j];a=a+v.a;b=b+v.b;c=c+v.c;
    }
    f[i]=(a-b*b/c)/.0012;
    focus[i]=-b/c;
    if(!(c.x>0.&&qFinite(f[i])&&qFinite(focus[i])))atomicAdd(bad,1);
}

// Build the 12x12 optical Hessian by exact quadratic polarization.
QK void qAxes(double*dirs){
    int j=threadIdx.x;if(j>=78)return;
    double*y=dirs+12*j;
    for(int i=0;i<12;i++)y[i]=0.;
    if(j<12){y[j]=1.;return;}
    j-=12;
    for(int a=0;a<11;a++){
        if(j<11-a){y[a]=y[a+1+j]=1.;return;}
        j-=11-a;
    }
}
QD int qPair(int i,int j){
    int a=i<j?i:j,b=i<j?j:i;
    return 12+a*(23-a)/2+b-a-1;
}
QK void qFitShape(const QJ*obj,QFit*record,int*bad){
    QFit&m=*record;
    double E[6][12],scale[6];
    for(int i=0;i<12;i++){
        m.gradient[i]=obj[i].u;
        for(int j=0;j<12;j++)m.H[12*i+j]=i==j?2.*obj[i].v:obj[qPair(i,j)].v-obj[i].v-obj[j].v;
        if(i<6)scale[i]=sqrt(m.H[12*i+i]);
    }
    for(int i=0;i<6;i++)for(int j=0;j<6;j++){
        E[i][j]=m.H[i*12+j]/(scale[i]*scale[j]);E[i][j+6]=double(i==j);
    }
    double piv=1.e80;
    for(int j=0;j<6;j++){
        double a=E[j][j];
        if(!(a>1.e-13&&isfinite(a))){atomicAdd(bad,1);return;}
        piv=fmin(piv,a);
        for(int k=0;k<12;k++)E[j][k]/=a;
        for(int i=0;i<6;i++)if(i!=j){
            double v=E[i][j];
            for(int k=0;k<12;k++)E[i][k]=fma(-v,E[j][k],E[i][k]);
        }
    }
    double defect=0.,scaled=0.,newton=0.,delta=0.,grad=0.,eye=0.,amp=0.;
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)
        m.inverse[6*i+j]=.5*(E[i][j+6]+E[j][i+6])/(scale[i]*scale[j]);
    for(int i=0;i<6;i++){
        double y=0.;
        for(int k=0;k<6;k++)y=fma(m.inverse[6*i+k],m.gradient[k],y);
        newton=fmax(newton,fabs(y));grad=fmax(grad,fabs(m.gradient[i]));
        delta+=.5*m.gradient[i]*y;
        for(int j=0;j<6;j++){
            double t=0.,e=-double(i==j);
            for(int k=0;k<6;k++){
                e=fma(m.H[12*i+k],m.inverse[6*k+j],e);
                t=fma(-m.inverse[6*i+k],m.H[12*k+j+6],t);
            }
            m.T[6*i+j]=t;eye=fmax(eye,fabs(e));amp=fmax(amp,fabs(t));
        }
    }
    for(int i=0;i<6;i++)for(int j=0;j<6;j++){
        double v=m.H[12*i+j+6],x=fabs(v);
        for(int k=0;k<6;k++){
            double r=m.H[12*i+k]*m.T[6*k+j];
            v+=r;x+=fabs(r);
        }
        defect=fmax(defect,fabs(v));scaled=fmax(scaled,fabs(v)/(1.+x));
    }
    double*d=m.checks;d[0]=piv;d[1]=eye;d[2]=defect;d[3]=scaled;d[4]=grad;
    d[5]=newton;d[6]=delta;d[7]=amp;
    if(!(eye<1.e-5&&scaled<1.e-6&&isfinite(amp+grad+delta)))atomicAdd(bad,1);
}
QD int qComb(int n,int k){
    int v=1;for(int i=1;i<=k;i++)v=v*(n+1-i)/i;return v;
}
QD int qMulti(int pos,int*v){
    int m=0;
    while(pos>=qComb(5+m,m)){pos-=qComb(5+m,m);++m;}
    int r=m;
    for(int k=0;k<5;k++){
        int j=r;
        for(;j>0;j--){
            int block=qComb(4-k+r-j,r-j);
            if(pos<block)break;
            pos-=block;
        }
        v[k]=j;r-=j;
    }
    v[5]=r;return m;
}
QK void qPrepare(const QFit*fit,double*dirs,int*index){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=534)return;
    int j=i<210?i:1+(i-210)/12,alpha[6];
    int deg=qMulti(j,alpha);
    if(i<210){
        int*r=index+7*i;r[0]=deg;
        for(int k=0;k<6;k++)r[k+1]=alpha[k];
    }
    double*d=dirs+12*i;
    for(int a=0;a<6;a++){
        double w=0.;
        for(int b=0;b<6;b++)w=fma(fit->T[6*a+b],double(alpha[b]),w);
        if(i>=210&&(i-210)%12/2==a)w+=(i&1)?-1.:1.;
        d[a]=w;d[6+a]=double(alpha[a]);
    }
}
QD double qWeight(const int*a,const int*b){
    double w=1.;
    for(int j=1;j<=6;j++){
        if(b[j]>a[j])return 0.;
        for(int i=1;i<=b[j];i++)w/=i;
        for(int i=1;i<=a[j]-b[j];i++)w/=-i;
    }
    return w;
}
// The geometry correction in a direction h is -K^{-1} b(h), where
// b_j(h) is the coefficient of r^2 t in F(rUh+t ez_j).
QK void qBend(const QFit*fit,const QJ*axes,const QJ*f,const int*mi,double*bend,int*bad){
    int k=threadIdx.x;if(k>=21)return;
    const int*a=mi+7*(k+7);double b[6]={};
    for(int i=1;i<=27;i++){
        double c=qWeight(a,mi+7*i);if(!c)continue;
        for(int j=0;j<6;j++){
            int t=210+12*(i-1)+2*j;
            double u=.5*(f[t].w-f[t+1].w)-axes[j].w;
            b[j]=fma(c,u,b[j]);
        }
    }
    double*y=bend+12*k;
    for(int i=0;i<6;i++){
        y[i]=b[i];y[i+6]=0.;
        for(int j=0;j<6;j++)y[i+6]=fma(-fit->inverse[6*i+j],b[j],y[i+6]);
        if(!isfinite(y[i+6]))atomicAdd(bad,1);
    }
}
QD double qMonomial(const int*a,const double*h){
    double v=1.;
    for(int k=0;k<6;k++)for(int t=0;t<a[k+1];t++)v*=h[k];
    return v;
}
QK void qLiftValues(const QJ*f,const int*mi,const double*dirs,const double*Y,double*reduced,int*bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=210)return;
    double r[12]={};
    for(int j=0;j<21;j++){
        double a=qMonomial(mi+7*(7+j),dirs+12*i+6);
        for(int t=0;t<12;t++)r[t]=fma(Y[12*j+t],a,r[t]);
    }
    double v=f[i].z;
    for(int j=0;j<6;j++)v=fma(.5*r[j],r[6+j],v);
    reduced[i]=v;if(!isfinite(v))atomicAdd(bad,1);
}
QK void qPolynomial(const QJ*f,const double*reduced,const int*mi,double*coef){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=210)return;
    const int*a=mi+7*i;int d=a[0];
    double c=0.;
    for(int j=0;j<=i;j++){
        double w=qWeight(a,mi+7*j);if(!w)continue;
        double v=d==0?f[j].x:d==1?f[j].u:d==2?f[j].v:d==3?f[j].w:reduced[j];
        c=fma(w,v,c);
    }
    coef[i]=c;
}
QK void qRecover(const QJ*f,const double*reduced,const double*dirs,const int*mi,
                const double*coef,double*rec){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=210)return;
    double m[5]={};
    for(int j=0;j<210;j++){
        const int*a=mi+7*j;
        m[a[0]]=fma(coef[j],qMonomial(a,dirs+i*12+6),m[a[0]]);
    }
    double v[5]={f[i].x,f[i].u,f[i].v,f[i].w,reduced[i]};
    for(int j=0;j<5;j++)rec[5*i+j]=(m[j]-v[j])/(1.+fabs(v[j]));
}

// Real catalogue contraction. The 210 monomials of total degree <= 4
// separate into two groups of 35. Costs are recomputed at each winner.
struct QTerm {double coord[3],y[35];};
struct QCoef {double b[35],d[35];};
QD void qTerms(const double*g,const double*k,QTerm&t){
    double a[3],b[3];qCoords(g,a);qCoords(k,b);
    for(int j=0;j<3;j++)t.coord[j]=a[j]-b[j];
    int u=0;
    for(int sum=0;sum<=4;sum++)for(int i=sum;i>=0;i--)for(int j=sum-i;j>=0;j--){
        double v=1.;for(int h=0;h<i;h++)v*=t.coord[0];
        for(int h=0;h<j;h++)v*=t.coord[1];
        for(int h=0;h<sum-i-j;h++)v*=t.coord[2];
        t.y[u++]=v;
    }
}
QD int qTermId(const int*e){
    int n=e[0]+e[1]+e[2],p=n-e[0];
    return n*(n+1)*(n+2)/6+p*(p+1)/2+e[2];
}
QK void qTables(const double*cat,int n,const double*ref,const int*mi,const double*coef,
             QTerm*left,QTerm*right,QCoef*matrix){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    QTerm a;qTerms(cat+3*i,ref,a);left[i]=a;
    qTerms(cat+3*i,ref+3,right[i]);
    QCoef b={};
    for(int j=0;j<210;j++){
        const int*e=mi+7*j;
        int p=qTermId(e+1),q=qTermId(e+4);
        if(e[0]<=2)b.b[q]=fma(a.y[p],coef[j],b.b[q]);
        else b.d[q]=fma(a.y[p],coef[j],b.d[q]);
    }
    matrix[i]=b;
}
QD double qAbsSq(const QTerm&t){return t.coord[0]*t.coord[0]+t.coord[1]*t.coord[1]+t.coord[2]*t.coord[2];}
QD bool qEqual(const double*g,const double*h){
    return g[0]==h[0]&&g[1]==h[1]&&g[2]==h[2];
}
QD double qRank(double v,double d,double r,double reg,double ceiling,int arm){
    double limited=d/(1.+fabs(d)/ceiling);
    return v+(arm?limited:0.)+reg*r*r;
}
QD void qWinner(double &v,int &i){
    for(int k=16;k;k>>=1){
        double a=__shfl_xor_sync(0xffffffff,v,k);
        int b=__shfl_xor_sync(0xffffffff,i,k);
        if(a<v||(a==v&&b<i)){v=a;i=b;}
    }
}
// Independent strata by a permutation of the ordered glass indices. The
// overall best survives. Every stratum is shared by both nomination rules.
QK void qScreen(const double*cat,int n,const int*valid,const double*omit,int m,
         const QTerm*left,const QTerm*right,const QCoef*matrix,int L,double radius,double reg,
         double cap,int batch,unsigned salt,int*best,int*report){
    int stratum=blockIdx.x,t=threadIdx.x;
    int N=n*n;
    double a=1.e40,b=1.e40;int u=-1,v=-1,all=0,filtered=0,low2=0,low4=0;
    const int offset=int(salt%unsigned(N));
    for(int k=t;k<batch;k+=blockDim.x){
        int pos=stratum+k*L;
        if(pos>=N)continue;
        int p=(pos+offset)%N,i=p/n,j=p-i*n;
        if(!valid[i]||!valid[j])continue;
        const double*g=cat+3*i,*h=cat+3*j;
        if(!((g[1]-1.)*(h[0]-h[2])<(h[1]-1.)*(g[0]-g[2])))continue;
        bool ok=true;for(int q=0;q<m;q++)if(qEqual(g,omit+6*q)&&qEqual(h,omit+6*q+3))ok=false;
        if(!ok)continue;
        ++all;
        double r=qAbsSq(left[i])+qAbsSq(right[j]);
        if(!(r<=radius*radius))continue;
        const auto &c=matrix[i];const auto &y=right[j];
        double f=0.,d=0.;
        for(int z=0;z<35;z++){if(z<10)f=fma(c.b[z],y.y[z],f);d=fma(c.d[z],y.y[z],d);}
        if(!isfinite(f+d))continue;
        ++filtered;
        if(f<.004300572892958893)++low2;
        if(f+d<.004300572892958893)++low4;
        double A=qRank(f,d,r,reg,cap,0),B=qRank(f,d,r,reg,cap,1);
        if(A<a||(A==a&&p<u)){a=A;u=p;}
        if(B<b||(B==b&&p<v)){b=B;v=p;}
    }
    atomicAdd(report,all);atomicAdd(report+1,filtered);
    atomicAdd(report+2,low2);atomicAdd(report+3,low4);
    qWinner(a,u);qWinner(b,v);
    __shared__ int row[2][4];__shared__ double vv[2][4];
    if(!(t&31)){row[0][t>>5]=u;row[1][t>>5]=v;vv[0][t>>5]=a;vv[1][t>>5]=b;}
    __syncthreads();
    if(t<32)for(int j=0;j<2;j++){
        double w=t<4?vv[j][t]:1.e40;int ix=t<4?row[j][t]:-1;
        qWinner(w,ix);
        if(!t){best[j*L+stratum]=ix;if(ix<0)atomicAdd(report+4,1);}
    }
}
QD void qTransport(const double*ref,const double*x,const double*g,double*z){
    double a=(ref[1]-1.)/(g[1]-1.),b=(ref[4]-1.)/(g[4]-1.);
    z[0]=x[0]*a;z[1]=x[1]*a;z[2]=x[2]*b;
    z[3]=x[3]*g[1]/ref[1];z[4]=x[4];z[5]=x[5]*g[4]/ref[4];
    z[6]=x[6];z[7]=.5;z[8]=.99999998;
}
QK void qPicks(const double*cat,int n,const double*ref,const double*x,const QFit*fit,
          const int*mi,const double*coef,const double*Y,const QTerm*left,const QTerm*right,
          const QCoef*matrix,const int*best,int L,double reg,double cap,int mode,int zero,
          double*X,double*G,int*ID,int*sl,double*logs,int*bad){
    int slot=blockDim.x*blockIdx.x+threadIdx.x;if(slot>=2*L)return;
    int arm=slot/L,p=best[arm*L+slot%L];if(p<0){atomicAdd(bad,1);return;}
    int i=p/n,j=p%n;double*d=logs+slot*14;
    double h[6],v[5]={},shape[6]={},extra[6]={};
    for(int r=0;r<3;r++){
        h[r]=left[i].coord[r];h[r+3]=right[j].coord[r];
        G[slot*6+r]=cat[3*i+r];G[slot*6+r+3]=cat[3*j+r];
    }
    for(int k=0;k<210;k++){
        const int*a=mi+7*k;double t=qMonomial(a,h);
        v[a[0]]=fma(t,coef[k],v[a[0]]);
        if(a[0]==2)for(int r=0;r<6;r++)extra[r]=fma(t,Y[12*(k-7)+6+r],extra[r]);
    }
    for(int r=0;r<6;r++)for(int k=0;k<6;k++)shape[r]=fma(fit->T[6*r+k],h[k],shape[r]);
    double c=0.,e=0.;
    for(int k=0;k<35;k++){c=fma(matrix[i].b[k],right[j].y[k],c);e=fma(matrix[i].d[k],right[j].y[k],e);}
    double error=fmax(fabs(v[0]+v[1]+v[2]-c),fabs(v[3]+v[4]-e));
    if(!(error<1.e-8))atomicAdd(bad,1);
    bool bend=mode<0?arm:mode;
    double y[9],mx=0.,m2=0.;
    for(int k=0;k<9;k++)y[k]=x[k];
    for(int k=0;k<6;k++){
        y[k]+=shape[k]+(bend?extra[k]:0.);
        mx=fmax(mx,fabs(shape[k]));m2=fmax(m2,fabs(extra[k]));
    }
    // Retain failed proposals for a paired audit. Keep initial guesses
    // inside the shape chart. Count any fallback separately.
    double w=1.;
    if(zero)w=0.;
    for(int k=0;k<10;k++){
        if(y[0]>=0.&&y[3]>=.20&&y[4]>=0.&&y[5]>=.20)break;
        w*=.5;
        for(int l=0;l<6;l++)y[l]=x[l]+w*(shape[l]+(bend?extra[l]:0.));
    }
    if(!(y[0]>=0.&&y[3]>=.20&&y[4]>=0.&&y[5]>=.20))w=0.;
    if(w==0.)for(int l=0;l<6;l++)y[l]=x[l];
    qTransport(ref,y,G+6*slot,X+9*slot);
    ID[2*slot]=i;ID[2*slot+1]=j;sl[slot]=10;
    double r=qAbsSq(left[i])+qAbsSq(right[j]);
    for(int l=0;l<5;l++)d[l]=v[l];
    d[5]=sqrt(r);d[6]=c;d[7]=c+e;d[8]=qRank(c,e,r,reg,cap,arm);d[9]=w;
    d[10]=mx;d[11]=m2;d[12]=error;d[13]=double(bend);
}

QK void qCross(const double*anchor,const double*targets,const double*known,int N,const int*mi,
               const double*coef,const double*Y,const QFit*fit,double*stats,double*displacement,
               double*profile,const double*refshape,const double*source){
    int j=threadIdx.x;if(j>=N)return;
    const double *g=targets+6*j;
    double h[6],y[6],v[5]={},r[6]={},z[6]={};
    for(int k=0;k<2;k++){
        qCoords(anchor+3*k,y+3*k);qCoords(g+3*k,h+3*k);
    }
    for(int k=0;k<6;k++)h[k]-=y[k];
    double radius=0.;
    for(int k=0;k<6;k++){
        radius+=h[k]*h[k];
        for(int l=0;l<6;l++)r[k]=fma(fit->T[k*6+l],h[l],r[k]);
    }
    for(int i=0;i<210;i++){
        const int*a=mi+7*i;double m=qMonomial(a,h);
        v[a[0]]=fma(coef[i],m,v[a[0]]);
        if(a[0]==2)for(int k=0;k<6;k++)z[k]=fma(Y[12*(i-7)+6+k],m,z[k]);
    }
    double two=v[0]+v[1]+v[2],four=two+v[3]+v[4];
    double*d=stats+8*j;
    d[0]=sqrt(radius);d[1]=known[j];d[2]=two;d[3]=four;
    d[4]=two-known[j];d[5]=four-known[j];d[6]=0.;d[7]=0.;
    double yr[9];qTransport(g,refshape+9*j,anchor,yr);
    for(int k=0;k<6;k++){
        displacement[12*j+k]=r[k];displacement[12*j+6+k]=h[k];profile[6*j+k]=z[k];
        double err=yr[k]-source[k];
        d[6]=fmax(d[6],fabs(err-r[k]));d[7]=fmax(d[7],fabs(err-r[k]-z[k]));
    }
}
QK void qPathTest(const double*dir,const double*step,const double*x,const double*g,
                  int N,double*X,double*G){
    int i=threadIdx.x;if(i>=N)return;
    const double*h=dir+12*i;
    double t=*step,yy[9];
    for(int j=0;j<9;j++)yy[j]=x[j];
    for(int j=0;j<6;j++)yy[j]+=t*h[j];
    QLens l;double delta[12];
    for(int k=0;k<12;k++)delta[k]=h[k]*t;
    qMake(x,g,delta,l);
    // Exact evaluation n_d(t), n_F(t), n_C(t), which are at most quadratic.
    for(int k=0;k<6;k++)G[6*i+k]=l.n[k].x+l.n[k].u+l.n[k].v;
    qTransport(g,yy,G+6*i,X+9*i);X[9*i+8]=x[8];
}
