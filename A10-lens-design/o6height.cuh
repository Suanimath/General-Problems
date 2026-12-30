// Two variable heights at fixed first-order map and Petzval sum.
// Signs may be reversed together before using this positive-height chart.
// b[] are strictly positive optical translations d/n between powered faces.
// w[] = 1/(n_in*n_out), not Abbé numbers. All arithmetic is device binary64.
#define OHF __device__ __forceinline__
struct OHPair {
    double A,B,L,K,q,d,ax,ay,bx,by,cx,cy;
    // u = 1/h_i, v = 1/h_j, L*u + B*v + d*u*v = K, u=A*t.
    OHF double eval(double t,double &der,double &u,double &v)const{
        u=A*t;
        const double r=B+d*u;
        v=K*(1.-t)/r;
        const double dv=-K*(B+d*A)/(r*r);
        const double iu=1./u,iv=1./v;
        const double ex=bx+cx*v,ey=by+cy*u;
        der=A*(ax+cy*iv-ex*iu*iu)+dv*(ay+cx*iu-ey*iv*iv);
        return (ax*u+ay*v)+(ex*iu+ey*iv)-q;
    }
    // Strictly convex, poles at both endpoints, at most two solutions.
    // We use the derivative to bracket the minimum, then solve on both
    // monotone pieces. Near a tangent root this is NOT a certified count.
    __device__ __noinline__ int bisect(double *xs,double*ys,double&minimum)const{
        constexpr double eps=1.e-12;
        double lo=eps,hi=1.-eps,der,u,v;
        #pragma unroll 1
        for(int k=0;k<52;k++){
            double t=.5*(lo+hi);eval(t,der,u,v);
            if(der<0.)lo=t;else hi=t;
        }
        const double center=.5*(lo+hi);
        minimum=eval(center,der,u,v);
        if(!(minimum<=2.e-12*(1.+fabs(q))))return 0;
        if(minimum>=0.){xs[0]=1./u;ys[0]=1./v;return 1;}
        int n=0;
        #pragma unroll 1
        for(int side=0;side<2;side++){
            double a=center,z=side?1.-eps:eps;
            if(!(eval(z,der,u,v)>0.))continue;
            #pragma unroll 1
            for(int k=0;k<54;k++){
                double t=.5*(a+z);
                if(eval(t,der,u,v)>0.)z=t;else a=t;
            }
            eval(.5*(a+z),der,u,v);
            xs[n]=1./u;ys[n]=1./v;n++;
        }
        return n;
    }
    // Adjacent surfaces have a stronger identity. On the transfer
    // hyperbola, all inverse heights cancel in the Petzval condition.
    // Shifted heights X=h_i-L/K and Y=h_j-B/K satisfy XY=J and
    // alpha*X+beta*Y=goal. Use positive sums to reconstruct either root.
    OHF int adjacent(double*xs,double*ys,double&minimum)const{
        const double alpha=bx+cx*K/B,beta=by+cy*K/L;
        const double goal=q-(bx*L+by*B)/K;
        const double J=(d*K+L*B)/(K*K);
        const double lower=2.*sqrt(alpha*beta*J);
        minimum=lower-goal;
        if(!(d>0.&&goal>0.&&minimum<=2.e-12*(1.+fabs(q))))return 0;
        const double U=.5*(goal+sqrt(fmax(0.,(goal-lower)*(goal+lower))));
        xs[0]=L/K+U/alpha;ys[0]=B/K+J*alpha/U;
        xs[1]=L/K+J*beta/U;ys[1]=B/K+U/beta;
        return minimum>=0.?1:2;
    }
    OHF int solve(double *xs,double*ys,double&minimum)const{
        return d>0.?adjacent(xs,ys,minimum):bisect(xs,ys,minimum);
    }
};
template<int N> struct OHeight {
    double h[N],w[N],b[N-1],in,out;
    OHF double shear()const{
        double x=0.;
        for(int k=0;k<N-1;k++)x+=b[k]/(h[k]*h[k+1]);
        return x;
    }
    OHF double restore(double*ph)const{
        double prev=in,P=0.;
        for(int k=0;k<N;k++){
            double next=k==N-1?out:(h[k+1]-h[k])/b[k];
            ph[k]=(prev-next)/h[k];P+=w[k]*ph[k];prev=next;
        }
        return P;
    }
    // Build only with internal i<j. Handles adjacent vertices too.
    __device__ __noinline__ bool equation(int i,int j,double Z,double petz,OHPair &a)const{
        if(!(i>=1&&i<j&&j<N-1))return false;
        a=OHPair{};
        a.K=Z;
        a.q=w[0]*in/h[0]-w[N-1]*out/h[N-1]-petz;
        #pragma unroll 1
        for(int k=0;k<N-1;k++){
            if(!(b[k]>0.&&w[k]>0.&&w[k+1]>0.))return false;
            double r=1./b[k];
            bool l=(k==i||k==j),f=(k+1==i||k+1==j);
            if(!l&&!f){
                if(!(h[k]>0.&&h[k+1]>0.))return false;
                a.K-=b[k]/(h[k]*h[k+1]);
                a.q+=(h[k+1]-h[k])*r*(w[k+1]/h[k+1]-w[k]/h[k]);
            }else{
                a.q+=(w[k]+w[k+1])*r;
                if(l&&f){
                    a.d=b[k];a.cx=w[k+1]*r;a.cy=w[k]*r;
                }else{
                    int x=l?k:k+1,y=l?k+1:k;
                    if(!(h[y]>0.))return false;
                    if(x==i){
                        a.L+=b[k]/h[y];a.ax+=w[x]*r*h[y];a.bx+=w[y]*r/h[y];
                    }else{
                        a.B+=b[k]/h[y];a.ay+=w[x]*r*h[y];a.by+=w[y]*r/h[y];
                    }
                }
            }
        }
        if(!(a.K>0.&&a.L>0.&&a.B>0.&&a.bx>0.&&a.by>0.))return false;
        a.A=a.K/a.L;
        return true;
    }
};
#undef OHF
