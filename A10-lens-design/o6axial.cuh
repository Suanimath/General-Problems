// Fixed axial heights; three positive inverse lengths x=m/d. A d-line
// Petzval target or a first-order chromatic target is affine in x. Two
// such rows together with the d-line shear give a convex scalar equation.
#define OADEV __device__ __forceinline__
struct OARoot {
    double v[3],u[3],a[3],minimum,conditioning,h1,h2,sol[2];
    OADEV double eval(double t,double&dp) const{
        double s=-1.;dp=0.;
        for(int i=0;i<3;i++){
            const double r=1./fma(t,u[i],v[i]),q=a[i]*r;
            s+=q;dp-=q*r*u[i];
        }
        return s;
    }
    OADEV double y(int j,int k)const{return fma(u[k],sol[j],v[k]);}
    __device__ __noinline__ int solve(const double*p,const double*q,
                                    const double*lengths,const double*upper){
        // p[0:3] y = p[3], x_i=x0_i*y_i. lengths_i/y_i sum to 1.
        double amax=0.,bmax=0.;
        for(int k=0;k<3;k++){
            amax=fmax(amax,fabs(p[k]));bmax=fmax(bmax,fabs(q[k]));a[k]=lengths[k];
        }
        conditioning=0.;minimum=1.e30;
        if(!(amax>0.&&bmax>0.))return 0;
        int i=-1;double pivot=0.;
        for(int k=0;k<3;k++){
            int j=(k+1)%3,l=(k+2)%3;
            u[k]=p[j]*q[l]-q[j]*p[l];
            if(fabs(u[k])>fabs(pivot)){pivot=u[k];i=k;}
        }
        conditioning=fabs(pivot)/(amax*bmax);
        if(!(i>=0&&conditioning>2.e-12))return 0;
        int j=(i+1)%3,k=(i+2)%3;
        v[i]=1.;
        v[j]=((p[3]-p[i])*q[k]-(q[3]-q[i])*p[k])/pivot;
        v[k]=(p[j]*(q[3]-q[i])-q[j]*(p[3]-p[i]))/pivot;
        double lo=-1.e90,hi=1.e90;
        for(int e=0;e<3;e++){
            u[e]/=pivot;
            if(!(a[e]>0.&&upper[e]>0.&&isfinite(v[e])))return 0;
            double lower=a[e]*(1.-5.e-13),up=upper[e]*(1.+5.e-13);
            if(u[e]==0.){
                if(!(v[e]>=lower&&v[e]<=up))return 0;
            }else{
                double x=(lower-v[e])/u[e],z=(up-v[e])/u[e];
                lo=fmax(lo,u[e]>0.?x:z);hi=fmin(hi,u[e]>0.?z:x);
            }
        }
        if(!(hi>=lo))return 0;
        double dl,dh,der;
        double fl=eval(lo,dl),fh=eval(hi,dh);
        double m;
        if(dl>=0.)m=lo;
        else if(dh<=0.)m=hi;
        else{
            double l=lo,h=hi;
            #pragma unroll 1
            for(int s=0;s<66;s++){
                double x=l+.5*(h-l);
                if(x==l||x==h)break;
                eval(x,der);
                if(der<0.)l=x;else h=x;
            }
            m=l+.5*(h-l);
        }
        h1=lo;h2=hi;
        minimum=eval(m,der);
        if(!(minimum<5.e-12))return 0;
        if(minimum>=0.){sol[0]=m;return 1;}
        int n=0;
        for(int side=0;side<2;side++){
            double l=m,h=side?hi:lo;
            if(h==m||(side?fh:fl)<-5.e-12)continue;
            #pragma unroll 1
            for(int s=0;s<68;s++){
                double x=l+.5*(h-l);
                if(x==l||x==h)break;
                if(eval(x,der)>0.)h=x;else l=x;
            }
            sol[n++]=l+.5*(h-l);
        }
        return n;
    }
};
template<int N> struct OAAxis{
    double h[N],in,out,b[N-1],medium[N+1][3]; // object medium is index 0
    // target[0] = P; target[1,2] = d-line axial W in F-d,C-d directions
    OADEV double weight(int i)const{return 1./(medium[i][1]*medium[i+1][1]);}
    OADEV double ratio(int i,int k)const{
        double m=medium[i+1][1]-medium[i][1];
        return ((medium[i+1][k]-medium[i+1][1])-(medium[i][k]-medium[i][1]))/m;
    }
    OADEV double col(int i,int t)const{
        double delta=h[i+1]-h[i];
        if(t==0)return delta*(weight(i+1)/h[i+1]-weight(i)/h[i]);
        int k=t==1?0:2;
        double eps=(medium[i+1][k]-medium[i+1][1])/medium[i+1][1];
        return delta*(ratio(i,k)*h[i]-ratio(i+1,k)*h[i+1]+eps*delta);
    }
    OADEV double row(int t)const{
        int k=t==1?0:2;
        double v=t==0?weight(0)*in/h[0]-weight(N-1)*out/h[N-1]
                       :ratio(N-1,k)*h[N-1]*out-ratio(0,k)*h[0]*in;
        for(int i=0;i<N-1;i++)v+=col(i,t)/b[i];
        return v;
    }
    OADEV double shear()const{
        double z=0.;
        for(int i=0;i<N-1;i++)z+=b[i]/(h[i]*h[i+1]);
        return z;
    }
    // fix either P, W_F-W_C or W_F,W_C. Device solver bounds are on
    // physical lengths converted to reduced translations by the caller.
    __device__ __noinline__ int invert(const int*t,const double*minimum,double Z,
                        const double*goal,int family,OARoot&r) const{
        double p[4],q[4],a[3],upper[3];
        double err[3];
        for(int j=0;j<3;j++)err[j]=goal[j]-row(j);
        p[3]=err[family?1:0];q[3]=family?err[2]:err[1]-err[2];
        for(int k=0;k<3;k++){
            int i=t[k];Z+=b[i]/(h[i]*h[i+1]);
            double f=col(i,1),c=col(i,2);
            p[k]=(family?f:col(i,0))/b[i];q[k]=(family?c:f-c)/b[i];
            p[3]+=p[k];q[3]+=q[k];
            upper[k]=b[i]/minimum[k];
        }
        Z-=shear();
        if(!(Z>0.))return 0;
        for(int k=0;k<3;k++){int i=t[k];a[k]=b[i]/(Z*h[i]*h[i+1]);}
        return r.solve(p,q,a,upper);
    }
    OADEV void power(double*phi)const{
        double p=in;
        for(int i=0;i<N;i++){
            double q=i==N-1?out:(h[i+1]-h[i])/b[i];
            phi[i]=(p-q)/h[i];p=q;
        }
    }
};
#undef OADEV
