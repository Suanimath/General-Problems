// Paired-surface transfer in vertex-plane coordinates. Work in transverse
// optical momentum and keep the difference from the d-line paraxial map.
// Fused propagation is exact for finite skew rays. No power-series optics.
namespace couplet {
template <class T> struct V {
    T x,y;
    DX V operator+(V v)const{return {x+v.x,y+v.y};}
    DX V operator-(V v)const{return {x-v.x,y-v.y};}
    DX V operator*(T v)const{return {x*v,y*v};}
    DX V operator/(T v)const{return {x/v,y/v};}
    DX T dot(V v)const{return x*v.x+y*v.y;}
    DX T det(V v)const{return x*v.y-y*v.x;}
    DX T norm()const{return sq(x)+sq(y);}
};
template <class T> struct Glass {
    T n,n0;
};
template <class T> struct Path {
    V<T> x,p,Q;
    T w,A,P;
    // x,p,w are the real ray at the vertex plane; A,P are the Gaussian
    // unit-height axial ray at d. Q=A p-P x-p_input is updated by defects.
    DX bool single(Glass<T> in, Glass<T> out, T c,T t){
        T n=in.n,m=out.n;
        T B=w-c*x.dot(p);
        T r=x.norm(),H=sq(B)-sq(c*n)*r;
        if(!pos(B)||!pos(H))return false;
        T ga=root(H),l=c*r/(B+ga),h=l*w;
        V<T> y=x+p*l;
        // Conserved squared angular momentum with respect to this centre.
        T xi=(p+x*(w*c)).norm()+sq(c*x.det(p));
        T W=sq(m)-xi;
        if(!pos(W)||!pos(T(1.)-c*h))return false;
        T gb=root(W);
        T dn=m-n,d0=out.n0-in.n0;
        T DK=(dn-d0)+dn*(xi/(n+ga)+xi/(m+gb))/(ga+gb);
        T K=d0+DK;
        V<T> dp=(x*DK+p*(l*K))*(-c);
        V<T> u=p-y*(K*c);
        T rr=sq(m)-u.norm();
        if(!pos(rr))return false;
        T z=root(rr);
        V<T> dx=(p-u*(w/z))*l;
        P=P-c*d0*A;
        Q=Q+dp*A-dx*P;
        T corr=(out.n0-m+u.norm()/(m+z))/(z*out.n0);
        Q=Q-u*(P*t*corr);
        A=A+P*t/out.n0;
        x=y+u*((t-h)/z);p=u;w=z;
        return true;
    }

    DX bool fused(Glass<T> in, Glass<T> out,T c,T d,T g,T t){
        T n=in.n,m=out.n,dc=d-c;
        T dn=T(1.)-in.n0,dm=out.n0-T(1.);
        T r=x.norm(),B=w-c*x.dot(p),H=sq(B)-sq(c*n)*r;
        if(!pos(B)||!pos(H))return false;
        T a0=root(H),l=c*r/(B+a0),h=l*w;
        V<T> y=x+p*l;
        T L=x.det(p);
        V<T> j=x*w,q=p+j*c;
        T b=q.norm()+sq(c*L),aa=T(1.)-b;
        if(!pos(aa)||!pos(T(1.)-c*h))return false;
        T a1=root(aa);
        T dK=(in.n0-n)+(T(1.)-n)*(b/(n+a0)+b/(T(1.)+a1))/(a0+a1);
        T K=dn+dK;
        V<T> u=p-y*(c*K);
        T ww=T(1.)-u.norm();
        if(!pos(ww))return false;
        T z=root(ww);
        // q is continuous through the first refraction. Shift the centre
        // by the real vertex gap and take a divided difference of |q|^2.
        V<T> dq=(j+y*K)*dc+u*(d*g);
        T db=dq.dot(q*T(2.)+dq)+dc*(c+d)*sq(L);
        T b2=b+db,a2sq=T(1.)-b2,a3sq=sq(m)-b2;
        if(!pos(a2sq)||!pos(a3sq))return false;
        T a2=root(a2sq),a3=root(a3sq);
        T dT=(m-n-(out.n0-in.n0))+
            (m-n)*(b/(n+a0)+b2/(m+a3))/(a0+a3)+
            db*(T(1.)/(a1+a2)-T(1.)/(a0+a3));
        T dK2=dT-dK,K2=dm+dK2;
        T U0=d*(out.n0-in.n0)-dc*dn,dU=d*dT-dc*dK,U=U0+dU;
        T z1=y.dot(u),H1=y.norm()+sq(h);
        T R=a1-dc*(z1+z*h)+d*g*z;
        if(!pos(R))return false;
        T sep=(dc*H1+T(2.)*g*(T(1.)-d*h)+d*sq(g))/(R+a2);
        // sep-g/z is the change in sag divided by the axial gap momentum.
        T ds=(dc*H1+d*g*(T(2.)*z1+sep-g*z)/z)/(R+a2);
        if(!pos(T(1.)-d*(h+z*ds)))return false;
        V<T> u0=p-x*(c*dn);
        V<T> eu=(x*dK+p*(l*K))*(-c)+u*(u.norm()/((T(1.)+z)*z));
        V<T> du=y*(-U)-u*(d*K2*sep);
        V<T> v=p+du;
        T w2=sq(m)-v.norm();
        if(!pos(w2))return false;
        T s=root(w2),dw=((m-n)*(m+n)-du.dot(p+v))/(s+w);
        V<T> dx=(p*(dw/w)-du)*(h/s)+eu*g+(u-v*(z/s))*ds;
        V<T> dp=(x*dU+p*(l*U))*T(-1.)-(u0*(dK2*g)+(eu*g+u*ds)*K2)*d;
        P=P-c*dn*A;A=A+g*P;P=P-d*dm*A;
        Q=Q+dp*A-dx*P;
        T corr=(out.n0-m+v.norm()/(m+s))/(s*out.n0);
        Q=Q-v*(P*t*corr);
        x=x+u0*g+dx+v*(t/s);
        A=A+P*t/out.n0;p=v;w=s;
        return true;
    }

    DX bool trace(Glass<T> n,Glass<T> m,const T*c,const T*t,T f,T delta,
                 V<T> ray,T si,T co,bool join,V<T>&image){
        x=ray;p={T(0.),si};w=co;Q={T(0.),T(0.)};A=T(1.);P=T(0.);
        Glass<T> air={T(1.),T(1.)};
        if(!single(air,n,c[0],t[0]))return false;
        if(join){
            if(!fused(n,m,c[1],c[2],t[1],t[2]))return false;
        }else{
            if(!single(n,air,c[1],t[1])||!single(air,m,c[2],t[2]))return false;
        }
        if(!single(m,air,c[3],T(0.)))return false;
        // P=-1/f. For a detector A*f+delta beyond the last vertex add
        // the air slope correction and the offset from the Gaussian plane.
        image=Q*f+p*((delta+A*f*p.norm()/(T(1.)+w))/w);
        return true;
    }
};
}

