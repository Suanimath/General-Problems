// A powered air-spaced element at an arbitrary position in a fixed system.
// Before the front vertex, [A,C]^T is the d-line first column.
// From the rear vertex (air) through the suffix, (a,b) is the lower row.
// The two skew rays are in the front vertex frame. The weights may include
// a signed sum and division by each true aimed entrance x. See O6_CONJUGATE.
struct O6Branch {
    double t,cr,h,q,check;
};
struct O6Transfer {
    double A,C,a,b,m,invf;
    XState before[2];
    double n[2],coef[2],goalH,goalQ;
    __device__ __forceinline__ double momentum(const XState&q)const{
        return q.x.x*q.p.z-q.x.z*q.p.x;
    }
    // Cancel a common factor before evaluating the thin-limit root.
    // Keep ordered positive and negative mathematical branches separate.
    __device__ __forceinline__ int quad(double v,double w,double r,double*t)const{
        if(fabs(v)<1.e-21){
            if(fabs(w)<1.e-18)return 0;
            t[0]=-r/w;return 1;
        }
        double d=w*w-4.*v*r;
        if(!(d>=0.))return 0;
        double z=-.5*(w+copysign(sqrt(d),w));
        if(z==0.){t[0]=0.;return 1;}
        double u=z/v,y=r/z;
        t[0]=fmin(u,y);t[1]=fmax(u,y);return d==0.?1:2;
    }
    // With known>0 simply evaluate the forward map, as an independent
    // check on replay. Otherwise solve matching H conditional on final Q.
    __device__ __noinline__ int candidates(double c,double known,O6Branch*out,int&traces)const{
        XState p[2];double H=0.,K=0.;
        for(int i=0;i<2;++i){
            p[i]=before[i];XStep j;++traces;
            if(!xStep(p[i],c,n[i],0.,j,true))return 0;
            H+=coef[i]*momentum(p[i]);K+=coef[i]*p[i].p.x;
        }
        double u=C-(m-1.)*c*A,l=u/m,D=a*A+b*u+invf,E=a*l,R=b*(1.-m);
        double L=H-goalH,T=R*(K-goalQ),t[2];
        int roots;
        if(known>0.){roots=1;t[0]=known;}
        else roots=quad(K*E,K*D+L*E+T*l,L*D+T*A,t);
        int mask=0;
        for(int j=0;j<roots;++j){
            if(!(t[j]>.85&&t[j]<110.))continue;
            double B=R*(A+t[j]*l);
            if(!(fabs(B)>1.e-9))continue;
            double cr=(D+E*t[j])/B;
            if(!(fabs(cr)<1.2))continue;
            double h=0.,q=0.;bool ok=true;
            for(int i=0;i<2;++i){
                XState r=p[i];
                r.x.z-=t[j];XStep e;++traces;
                if(!xStep(r,cr,1.,0.,e,true)){ok=false;break;}
                h+=coef[i]*momentum(r);q+=coef[i]*r.p.x;
            }
            if(!ok)continue;
            double check=fabs((h-H-t[j]*K)*cr+q-K);
            if(!isfinite(h+q+check)||check>1.e-9)continue;
            out[j]=O6Branch{t[j],cr,h-goalH,q-goalQ,check};
            mask|=1<<j;
        }
        return mask;
    }
    __device__ __noinline__ bool root(int j,double lo,double hi,double x,double y,double&c,
                                    O6Branch&r,int&traces)const{
        for(int it=0;it<42;++it){
            double k=x/(x-y);
            if(!(k>.01&&k<.99)||(it%5==4))k=.5;
            c=lo+(hi-lo)*k;
            O6Branch p[2];
            if(!(candidates(c,0.,p,traces)&(1<<j)))return false;
            r=p[j];
            if(fabs(r.q)<4.e-14&&fabs(r.h)<2.e-10)return true;
            if(r.q*x<=0.){hi=c;y=r.q;}else{lo=c;x=r.q;}
        }
        return fabs(r.q)<4.e-12&&fabs(r.h)<2.e-9;
    }
};
