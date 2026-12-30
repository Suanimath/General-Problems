// Projected residual interpolation. Add b*(e.d)^2, calibrated by
// one actual, previously evaluated chord. No quadratic interpolation of cost.
// Enforce the equality e.d=t by a multiplier, then minimize in t.
// Uses NZ, NC, weight[], dot() from the shared FP64 optical solver.
#ifdef __CUDACC__
#define S5 __device__ __noinline__
#define SM5 __device__ __forceinline__
#else
#define S5 inline
#define SM5 inline
#endif
struct Segment5{
    double d0[NZ],d1[NZ],d2[NZ],g[4];
    double coeff[NC][3];
    SM5 double rate(double t)const{return g[0]+t*(g[1]+t*(g[2]+t*g[3]));}
    SM5 double slack(int k,double t)const{
        return coeff[k][0]+t*(coeff[k][1]+t*coeff[k][2]);
    }
};
SM5 int qroots5(double a,double b,double c,double*x){
    if(a==0.){
        if(b==0.)return 0;
        x[0]=-c/b;return 1;
    }
    double disc=b*b-4.*a*c;
    if(disc<0.)return 0;
    double z=-.5*(b+copysign(sqrt(disc),b));
    if(z==0.){x[0]=0.;return 1;}
    double u=z/a,v=c/z;
    x[0]=fmin(u,v);x[1]=fmax(u,v);
    return disc==0.?1:2;
}
struct Record5{
    double v[NZ],val,where,mult;
    unsigned mask;
    int regions,solves,degree,status,changes;
    SM5 void reset(){
        for(int i=0;i<NZ;i++)v[i]=0.;
        val=1.e300;where=mult=0.;mask=0;regions=solves=degree=changes=status=0;
    }
};
struct Curve5{
    const double (*H)[NZ];const double *g,*A,*sl,*e,*gb,*c;
    double rb,bb,damp,mu;
    int p;
    SM5 void setup(const double data[NZ][NZ],const double*linear,const double*jac,const double*slack,
             const double*axis,const double*cross,const double*constraint,double r0,double b0,
             double stepmu,double lm,int dof){
        H=data;g=linear;A=jac;sl=slack;e=axis;gb=cross;c=constraint;
        rb=r0;bb=b0;mu=stepmu;damp=lm;p=dof;
    }
    SM5 double weight2(int i)const{double w=weight[i]*mu;return w*w;}
    // Unshifted score constant ||r||^2 is omitted throughout.
    S5 double value(const double*v,double t)const{
        double u=t*t,score=2.*dot(g,v,p)+u*(2.*rb+2.*dot(gb,v,p)+u*bb);
        for(int k=0;k<p;k++)score+=v[k]*(dot(H[k],v,p)+damp*damp*v[k]);
        for(int k=0;k<NC;k++){
            double l=sl[k]+dot(A+NZ*k,v,p)+c[k]*u;
            if(l<0.)score+=weight2(k)*l*l;
        }
        return score;
    }
    S5 bool segment(unsigned mask,Segment5& seg)const{
        double L[NZ][NZ],d0[NZ],d1[NZ],d2[NZ];
        for(int i=0;i<p;i++){
            for(int j=0;j<=i;j++)L[i][j]=H[i][j];
            L[i][i]+=damp*damp;d0[i]=-g[i];d1[i]=e[i];d2[i]=-gb[i];
        }
        for(int k=0;k<NC;k++)if(mask&(1u<<k)){
            const double* a=A+k*NZ;
            double w=weight2(k);
            for(int i=0;i<p;i++){
                double z=w*a[i];
                d0[i]-=z*sl[k];d2[i]-=z*c[k];
                for(int j=0;j<=i;j++)L[i][j]+=z*a[j];
            }
        }
        // One factorization for three right hand sides.
        for(int i=0;i<p;i++){
            for(int j=0;j<=i;j++){
                double a=L[i][j]-dot(L[i],L[j],j);
                if(i==j){
                    if(!(a>0.))return false;
                    L[i][j]=sqrt(a);
                }else L[i][j]=a/L[j][j];
            }
            d0[i]=(d0[i]-dot(L[i],d0,i))/L[i][i];
            d1[i]=(d1[i]-dot(L[i],d1,i))/L[i][i];
            d2[i]=(d2[i]-dot(L[i],d2,i))/L[i][i];
        }
        for(int i=p-1;i>=0;i--){
            for(int j=i+1;j<p;j++){
                d0[i]-=L[j][i]*d0[j];d1[i]-=L[j][i]*d1[j];d2[i]-=L[j][i]*d2[j];
            }
            d0[i]/=L[i][i];d1[i]/=L[i][i];d2[i]/=L[i][i];
        }
        const double tau=dot(e,d1,p);
        if(!(tau>0.))return false;
        double u0=-dot(e,d0,p)/tau,u1=1./tau,u2=-dot(e,d2,p)/tau;
        for(int i=0;i<p;i++){
            seg.d0[i]=d0[i]+u0*d1[i];seg.d1[i]=u1*d1[i];seg.d2[i]=d2[i]+u2*d1[i];
        }
        // Half the profile derivative from the envelope theorem.
        double q0=rb+dot(gb,seg.d0,p),q1=dot(gb,seg.d1,p),q2=bb+dot(gb,seg.d2,p);
        for(int k=0;k<NC;k++){
            const double* a=A+k*NZ;
            double* r=seg.coeff[k];
            r[0]=sl[k]+dot(a,seg.d0,p);r[1]=dot(a,seg.d1,p);r[2]=c[k]+dot(a,seg.d2,p);
            if(mask&(1u<<k)){
                double w=weight2(k)*c[k];q0+=w*r[0];q1+=w*r[1];q2+=w*r[2];
            }
        }
        seg.g[0]=u0;seg.g[1]=u1+2.*q0;seg.g[2]=u2+2.*q1;seg.g[3]=2.*q2;
        return true;
    }
    S5 void consider(const Segment5&s,unsigned mask,double t,Record5& best)const{
        double v[NZ];
        for(int i=0;i<p;i++)v[i]=s.d0[i]+t*(s.d1[i]+t*s.d2[i]);
        double point=dot(e,v,p);
        if(!(fabs(point-t)<5.e-7*(1.+fabs(t))))return;
        double objective=value(v,point);
        if(objective<best.val){
            for(int i=0;i<p;i++)best.v[i]=v[i];
            best.val=objective;best.where=point;best.mult=s.rate(t);best.mask=mask;
        }
    }
    S5 void minimum(const Segment5&s,unsigned mask,double left,double right,Record5& best)const{
        // Cubic derivative is monotone between the critical points.
        // Test both endpoints as well as flat and multiple roots.
        double pts[4],ext[2];int count=1;
        pts[0]=left;
        int m=qroots5(3.*s.g[3],2.*s.g[2],s.g[1],ext);
        for(int j=0;j<m;j++)if(ext[j]>left&&ext[j]<right)pts[count++]=ext[j];
        pts[count++]=right;
        for(int j=0;j<count;j++)consider(s,mask,pts[j],best);
        for(int j=0;j<count-1;j++){
            double lo=pts[j],hi=pts[j+1];
            if(s.rate(lo)>=0.||s.rate(hi)<=0.)continue;
            for(int i=0;i<43;i++){
                double md=.5*(lo+hi);
                if(s.rate(md)<0.)lo=md;else hi=md;
            }
            ++best.degree;
            consider(s,mask,.5*(lo+hi),best);
        }
    }
    S5 bool follow(double low,double high,Record5&best,int budget=64)const{
        best.reset();
        if(!(high>low))return false;
        unsigned mask=0;
        for(int k=0;k<NC;k++)if(sl[k]<0.)mask|=1u<<k;
        double t=low;
        Segment5 s;
        for(int turn=0;turn<budget;turn++){
            ++best.solves;
            if(!segment(mask,s)){best.status=1;return false;}
            // Determine the optimal active set immediately to the right.
            // Inconclusive switches are reported, never certified as optima.
            double probe=fmin(high,t+5.e-10*(1.+fabs(t)));
            double worst=2.e-13;int edge=-1;
            for(int k=0;k<NC;k++){
                const double v=s.slack(k,probe)*weight[k]*((mask&(1u<<k))?1.:-1.);
                if(v>worst){worst=v;edge=k;}
            }
            if(edge>=0){
                mask^=1u<<edge;++best.changes;continue;
            }
            double until=high;
            for(int k=0;k<NC;k++){
                const double* q=s.coeff[k];
                double x[2];int count=qroots5(q[2],q[1],q[0],x);
                for(int h=0;h<count;h++){
                    if(x[h]<=probe||x[h]>=until)continue;
                    double slope=q[1]+2.*q[2]*x[h];
                    if((mask&(1u<<k))?slope>0.:slope<0.)until=x[h];
                }
            }
            if(!(until>t)){best.status=2;return false;}
            minimum(s,mask,t,until,best);
            ++best.regions;
            if(until>=high){
                best.status=0;
                return best.val<1.e299;
            }
            t=until;
        }
        best.status=3;return false;
    }
};

