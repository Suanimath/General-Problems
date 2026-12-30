#undef D
// Mechanical inheritance after removing the adjacent null faces k, k+1.
// The two neighbouring distances (including sensor distance when k=10)
// form one interval. For an internal air null the two halves inherit the
// common clear aperture of the outer surfaces.
extern "C" void inherited(int k,int R,int N,const double *cfg,const double *S,const double *T,const double *Y,double *out){
    const int cnt=30*N, M=cnt+12;
    auto face=[k](int i){return i+(i>=k?2:0);};
    for(int l=0;l<R;l++){
        const double *D=T+45*l+1;
        const double *rad=Y+cnt,*grad=rad+M*l;
        double r[10],dr[10];
        for(int i=0;i<10;i+=2){
            const int a=face(i),b=face(i+1),e=rad[a]>=rad[b]?a:b;
            const double z=sqrt(rad[e]);
            r[i]=r[i+1]=cfg[4]*z+cfg[5];
            dr[i]=dr[i+1]=l?.5*cfg[4]*grad[e]/z:0.;
        }
        double total=0;
        for(int i=0;i<10;i++){
            const int a=face(i),b=face(i+1),g=(i==9||r[i]<=r[i+1])?i:i+1;
            double d=0.;
            for(int j=a;j<b;j++)d+=(l?D:S)[12+j];
            total+=d;
            const double v=r[g],u=dr[g];
            auto sag=[&](int j){
                const double c=S[j],z=sqrt(max(.0001,1.-c*c*v*v));
                return l?(u*v*c+D[j]*v*v/(1.+z))/z:c*v*v/(1.+z);
            };
            out[3*i]=d-(l?0.:(i==9?10.+cfg[3]:i%2?cfg[2]:2.+cfg[3]));
            out[3*i+1]=i==9?!l:d-sag(a)+sag(b)-(l?0.:(i%2?cfg[2]:1.+cfg[3]));
            out[3*i+2]=l?-(S[a]>0?1.:-1.)*(D[a]*r[i]+S[a]*dr[i]):.992-fabs(S[a])*r[i];
        }
        out[30]=(l?0.:80-2*cfg[3])-total;
        out+=31;
    }
}
extern "C" void readwork(long long *ptr){
    for(int i=0;i<12;++i)ptr[i]=cost[i];
}

// Collect the adjoint at a cut through a zero-thickness identity.
extern "C" void capture(int i, double* dst){monitor_i=i; monitor_buffer=dst;}
extern "C" void pull(double shift){monitor_pull=shift;}
// Discrete glass prices separate by wavelength. A Mobius change of the
// variable m^2-1 makes both binomial series converge uniformly on a catalogue.
struct SPSpectral {
    int J;
    double mid,err,perm[3][2][66],offset,weight;
    std::vector<double> z,root;
    SPSpectral(int ng,const double *g):J(0){
        if(ng<64)return;
        double lo=1.e100,hi=0.;
        for(int i=0;i<3*ng;i++){
            const double y=g[i]*g[i]-1.;
            lo=min(lo,y);hi=max(hi,y);
        }
        if(lo<=0. || hi<=lo)return;
        mid=sqrt(lo*hi);
        const double rho=(hi-mid)/(hi+mid);
        if(!(rho>0. && rho<.57))return;
        J=2;
        err=rho*rho;
        while(err>1.e-16 && J<65){err*=rho;J++;}
        if(err>1.e-15){J=0;return;}
        err/=((1.-rho)*sqrt(1.-rho));
        z.resize(3*ng);root.resize(3*ng);
        for(int i=0;i<3*ng;i++){
            const double y=g[i]*g[i]-1.;
            z[i]=(y-mid)/(y+mid);
            root[i]=sqrt(1.-z[i]);
        }
    }
    template<typename T> void moments(const T &buf){
        std::memset(perm,0,sizeof(perm));
        double a[66],b[66];
        a[0]=b[0]=1.;
        for(int j=1;j<J;j++){
            a[j]=a[j-1]*(1.5-j)/j;
            b[j]=b[j-1]*(.5-j)/j;
        }
        weight=offset=0.;
        for(const auto &p:buf){
            const double D=1.-p.Q,r=(mid-D)/(mid+D),A=sqrt(mid+D);
            const double pa=p.alpha*A,pb=p.beta/A;
            offset-=p.alpha*p.a+p.beta/p.a;
            weight+=fabs(pa)+fabs(pb);
            double *u=perm[p.wave][0],*v=perm[p.wave][1],power=1.;
            for(int j=0;j<J;j++){
                u[j]+=pa*power;v[j]+=pb*power;power*=r;
            }
        }
        for(int i=0;i<3;i++)for(int j=0;j<J;j++){
            perm[i][0][j]*=a[j];perm[i][1][j]*=b[j];
        }
    }
    double eval(int m)const{
        double result=offset;
        for(int i=0;i<3;i++){
            double a=0.,b=0.,t=z[3*m+i],f=root[3*m+i];
            for(int j=J-1;j>=0;j--){a=a*t+perm[i][0][j];b=b*t+perm[i][1][j];}
            result+=a/f+b*f;
        }
        return result;
    }
};
// λ·δz = -λ_x ∂H/∂p + λ_p ∂H/∂x, where
// H = -(sqrt(m² - n² (1-D)) - n sqrt(D)) z h / (b+sqrt(D)).
// A sphere has |P|²/2 = P.z/c = z h/(b+sqrt(D)), not path length divided by c.
// Each input row is (wave,n,x,y,u,v,w,lambda_x,lambda_y,lambda_u,lambda_v).
// Last two channels are conjugate to unit direction cosines, not n times them.
extern "C" int price(int nrows,const double *rows,const double *curves,int nb,const double *glass,int ng,
                     double *result,double *diag,double gamma){
    struct Node {double alpha,beta,a,Q;int wave;};
    std::vector<Node> buf(nrows);
    int nvalid=0;
    SPSpectral expand(ng,glass);
    if(expand.J)for(int i=0;i<nrows;i++)if(rows[11*i+1]!=1.)expand.J=0;
    for(int j=0;j<nb;j++){
        double c=curves[j],a0=1.e100;bool valid=true;
        for(int i=0;i<nrows;i++){
            const double *w=rows+i*11;
            const double n=w[1],x=w[2],y=w[3],u=w[4],v=w[5],z=w[6];
            const double dx=w[9]/n,dy=w[10]/n,du=-w[7]/n,dv=-w[8]/n;
            const double h=x*x+y*y,b=z-c*(x*u+y*v),D=b*b-c*c*h;
            if(!(D>1.e-5 && b>0.)){valid=false;break;}
            a0=min(a0,D);
            const double dh=2*(x*dx+y*dy);
            const double dz=-(u*du+v*dv)/z;
            const double db=dz-c*(x*du+y*dv+u*dx+v*dy);
            const double dD=2*b*db-c*c*dh;
            const double B=sqrt(D),K=1/(b+B),W=h*K;
            buf[i]={z*K*(W*(db+.5*dD/B)-dh)-dz*W,-.5*z*W*n*n*dD,n*B,n*n*(1-D),int(w[0])};
        }
        diag[j]=valid?a0:-1.;
        if(valid)nvalid++;
        if(valid && expand.J)expand.moments(buf);
        for(int k=0;k<ng;k++){
            const double *m=glass+3*k;
            double val=gamma*(m[1]-rows[1]); // incident is air on a glass cut
            if(!valid){result[ng*j+k]=NAN;continue;}
            if(expand.J){
                const double proxy=val+expand.eval(k);
                if(fabs(proxy)>(1.e-11+expand.err)*expand.weight){result[ng*j+k]=proxy;continue;}
            }
            for(auto &p:buf){
                const double ss=m[p.wave]*m[p.wave]-p.Q;
                if(!(ss>.00001)){val=NAN;break;}
                const double s=sqrt(ss);
                val+=(s-p.a)*(p.alpha-p.beta/(p.a*s));
            }
            result[ng*j+k]=val;
        }
    }
    return nvalid;
}


