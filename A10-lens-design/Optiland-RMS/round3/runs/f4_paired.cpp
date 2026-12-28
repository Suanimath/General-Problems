// Dual lower support of the broadband sum of squares in physical coordinates.
// Interval operations do not change the caller's rounding mode.
#include <algorithm>
#include <limits>
#include <vector>
#include <cmath>
#include <quadmath.h>
#include <cfenv>
using namespace std;
namespace {
struct Fail{int code;};
void require(bool a,int c){if(!a)throw Fail{c};}
using Q=__float128;
static_assert(numeric_limits<double>::is_iec559);
inline double prev(double x){return nextafter(x,-INFINITY);}
inline double nextv(double x){return nextafter(x,INFINITY);}
inline Q prev(Q x){return nextafterq(x,-HUGE_VALQ);}
inline Q nextv(Q x){return nextafterq(x,HUGE_VALQ);}
template<class T>struct Int {
    T a,b;
    Int(T v=0):a(v),b(v){}
    Int(T l,T h):a(l),b(h){}
    T mag()const{return max(-a,b);}
    Int operator-()const{return {-b,-a};}
    Int operator+(Int y)const{return {prev(a+y.a),nextv(b+y.b)};}
    Int operator-(Int y)const{return {prev(a-y.b),nextv(b-y.a)};}
    Int operator*(Int y)const{
        T u=a*y.a,v=a*y.b,r=b*y.a,s=b*y.b;
        return {prev(min(min(u,v),min(r,s))),nextv(max(max(u,v),max(r,s)))};
    }
    Int inv()const{require(a>0||b<0,2);return {prev(T(1)/b),nextv(T(1)/a)};}
    Int operator/(Int y)const{return *this*y.inv();}
};
using H=Int<Q>;
using I=Int<double>;
H tor(I x){return H(x.a,x.b);}
I tod(H x){return {prev(double(x.a)),nextv(double(x.b))};}
H root(H x){
    require(x.a>0,3);
    Q a=sqrtq(x.a),b=sqrtq(x.b);
    for(int i=0;i<8 && nextv(a*a)>x.a;i++)a=prev(a);
    for(int i=0;i<8 && prev(b*b)<x.b;i++)b=nextv(b);
    require(a>0&&nextv(a*a)<=x.a&&prev(b*b)>=x.b,4);
    return {a,b};
}
I root(I x){require(x.a>0,5);return {prev(sqrt(x.a)),nextv(sqrt(x.b))};}
I narrow(I x,I y){I z(max(x.a,y.a),min(x.b,y.b));require(z.a<=z.b,6);return z;}
constexpr int N=25,K=N+2;
double w[K];

struct Operation{
    int u,v;
    I a,b;
    double radius;
    int kind;
    double factor,delta,local;
    I d[K];
};
vector<Operation> tape;
int origin,inputs[K];
I slopes[K];
int record(int u,I a=0.,int v=-1,I b=0.,double radius=0.,int kind=0,double factor=1.){
    tape.push_back({u,v,a,b,radius,kind,factor});
    return int(tape.size())-1;
}
struct J {
    int id=-1;
    double spread()const{return (v-tod(q)).mag();}

    H q;I v,d[K];
    J(double a=0.):q(a),v(a),d{}{}
    J(H a):q(a),v(tod(a)),d{}{}
    void tighten(){
        double s=0.;
        for(int i=0;i<K;i++)s=nextv(s+nextv(w[i]*d[i].mag()));
        v=narrow(v,tod(q)+I(-s,s));
        if(id>=0)copy(d,d+K,tape[id].d);
    }
    J operator-()const{
        J z;z.v=-v;z.q=-q;z.id=record(id,-1.);for(int i=0;i<K;i++)z.d[i]=-d[i];copy(z.d,z.d+K,tape[z.id].d);
        return z;
    }
    J operator+(const J&y)const{
        J z;z.q=q+y.q;z.v=v+y.v;z.id=record(id,1.,y.id,1.);
        for(int i=0;i<K;i++)z.d[i]=d[i]+y.d[i];
        z.tighten();return z;
    }
    J operator-(const J&y)const{
        J z;z.q=q-y.q;z.v=v-y.v;z.id=record(id,1.,y.id,-1.);
        for(int i=0;i<K;i++)z.d[i]=d[i]-y.d[i];
        z.tighten();return z;
    }
    J operator*(const J&y)const{
        J z;z.q=q*y.q;z.v=v*y.v;
        z.id=record(id,tod(y.q),y.id,tod(q),nextv(spread()*y.spread()),1);
        for(int i=0;i<K;i++)z.d[i]=d[i]*y.v+v*y.d[i];
        z.tighten();return z;
    }
    J operator*(H y)const{
        I b=tod(y);J z;z.q=q*y;z.v=v*b;z.id=record(id,b);
        for(int i=0;i<K;i++)z.d[i]=d[i]*b;
        z.tighten();return z;
    }
    J inv()const{
        J z;z.q=q.inv();z.v=v.inv();I m=-z.v*z.v;
        I b=tod(z.q);I delta=spread();
        z.id=record(id,-b*b,-1,0.,(b*b*delta*delta*z.v).mag(),2,(b*b*z.v).mag());
        for(int i=0;i<K;i++)z.d[i]=d[i]*m;
        z.tighten();return z;
    }
    J operator/(const J&y)const{return *this*y.inv();}
};
J root(const J&x){
    J z;z.q=root(x.q);z.v=root(x.v);I m=I(.5)/z.v;
    I b=I(.5)/tod(z.q),v=z.spread();
    z.id=record(x.id,b,-1,0.,(b*v*v).mag(),3,b.mag());
    for(int i=0;i<K;i++)z.d[i]=x.d[i]*m;
    z.tighten();return z;
}
J variable(H center,int i,H slope=1.){
    J z(center);z.d[i]=tod(slope);
    inputs[i]=z.id=record(-1);copy(z.d,z.d+K,tape[z.id].d);slopes[i]=tod(slope);
    z.v=z.v+z.d[i]*I(-w[i],w[i]);return z;
}
struct Bound{double remainder=0.;
    H q;I d[N];
    Bound(H a=0.):q(a),d{}{}
    explicit Bound(const J&x):q(x.q){copy(x.d,x.d+N,d);}
    void add(const Bound&v,H f){
        q=q+v.q*f;
        for(int j=0;j<N;j++)d[j]=d[j]+v.d[j]*tod(f);
    }
};
J sag(const J&c,const J&r){
    J h=c*r;
    return h*r/(J(1)+root(J(1)-h*h));
}


// Write b(u)-b_initial = (X,Y) + [P;Q] u with interval coefficients.
// Mean Jacobians along the segment between the initial point and the
// actual root stay in the Cartesian box of the previous proof.
void aim_hull(const J&fx,const J&fy,I X,I Y,I invdet){
    I a=fx.d[N],b=fx.d[N+1],c=fy.d[N],d=fy.d[N+1],P[N],Q[N];
    for(int j=0;j<N;j++){
        P[j]=(b*fy.d[j]-d*fx.d[j])*invdet;
        Q[j]=(c*fx.d[j]-a*fy.d[j])*invdet;
    }
    auto delta=[&](int i){
        if(i<0)return 0.;
        auto&n=tape[i];
        if(n.delta>=0.)return n.delta;
        I x=n.d[N],y=n.d[N+1];
        double rad=(x*X+y*Y).mag();
        for(int j=0;j<N;j++){
            I z=n.d[j]+x*P[j]+y*Q[j];
            rad=nextv(rad+nextv(w[j]*z.mag()));
        }
        n.delta=rad;return rad;
    };
    for(auto&op:tape)op.delta=-1.;
    for(int j=0;j<int(tape.size());j++){
        auto&o=tape[j];o.local=o.radius;
        if(!o.kind)continue;
        double d1=delta(o.kind==3?j:o.u);
        double d2=o.kind==1?delta(o.v):d1;
        o.local=min(o.local,nextv(o.factor*nextv(d1*d2)));
    }
}
struct Pair {I x,y; double radius;};
void pull(Bound&b,const J&z,const J&fx,const J&fy,I dx,I dy,vector<Pair>&records){
    // On F=0, Z = Z - ax*F_x - ay*F_y. Any real choice of ax, ay
    // gives a lower support after retaining the residual aim derivative.
    double ax=.5*(dx.a+dx.b),ay=.5*(dy.a+dy.b);
    vector<I> adj(tape.size());
    bool second=!records.empty();int loc=0;
    adj[z.id]=1.;
    adj[fx.id]=adj[fx.id]-I(ax);
    adj[fy.id]=adj[fy.id]-I(ay);
    H gap=z.q-H(ax)*fx.q-H(ay)*fy.q-b.q;
    double loss=tod(gap).mag();
    for(int j=int(tape.size())-1;j>=0;j--){
        const auto&n=tape[j];
        if(n.u>=0)adj[n.u]=adj[n.u]+n.a*adj[j];
        if(n.v>=0)adj[n.v]=adj[n.v]+n.b*adj[j];
        if(n.kind){
            if(second)records[loc++].y=adj[j];
            else records.push_back({adj[j],0.,n.local});
        }
    }
    for(int i=0;i<N;i++)b.d[i]=adj[inputs[i]]*slopes[i];
    for(int i=N;i<K;i++)loss=nextv(loss+nextv(adj[inputs[i]].mag()*w[i]));
    require(!second||loc==int(records.size()),17);
    b.remainder=loss;
}
struct Bundle {vector<Pair> records;Bound x,y,r0,r9,r10;I s0,s9,s10,vy;};
struct Camera{
    J c[12],t[12],stop,efl,fno,track;
    H n[3][13];
    double height,shift;
    double root_error=0.,derivative=0.,relative=0.,counter=0.;
    void start(const double*p,const double*g){
        J A=1.,B=0.,C=0.,D=1.,a,b;
        for(int k=0;k<3;k++){
            n[k][0]=1.;
            for(int j=0;j<12;j++)n[k][j+1]=j%2?H(1.):H(g[j/2*3+k]);
        }
        for(int j=0;j<12;j++){
            c[j]=variable(p[j],j,p[j]).inv();
            t[j]=variable(p[j+12],j+12,10.);
            track=track+t[j];
            J u=c[j]*(n[1][j+1]-n[1][j]);
            C=C-u*A;D=D-u*B;
            if(j==5){a=A;b=B;}
            A=A+C*t[j]*n[1][j+1].inv();
            B=B+D*t[j]*n[1][j+1].inv();
        }
        stop=variable(p[24],24,6.);
        height=double(a.q.a);shift=double(b.q.a);
        efl=-C.inv();fno=efl*a/(stop*H(2));
        require(a.v.a>0.&&efl.v.a>0.,7);
    }
    void guess(double&x,double&y,double si,double co,double px,double py,int k){
        auto run=[&](double a,double b,double&dx,double&dy){
            double u=0.,v=si,r=co;
            for(int j=0;j<=5;j++){
                double z=double(c[j].q.a),d=double(t[j].q.a),f=double(n[k][j].a)/double(n[k][j+1].a);
                double h=a*a+b*b,q=r-z*(a*u+b*v),cc=sqrt(q*q-z*z*h),L=z*h/(q+cc);
                a+=L*u;b+=L*v;
                if(j==5)break;
                double w=L*r,F=sqrt(1-f*f*(1-cc*cc))-f*cc;
                u=f*u-F*z*a;v=f*v-F*z*b;r=f*r+F*(1-z*w);
                a+=(d-w)*u/r;b+=(d-w)*v/r;
            }
            dx=a-px;dy=b-py;
        };
        x=px/height;y=(py-shift*si/co)/height;
        for(int j=0;j<8;j++){
            double p,q,a,b,d,e;
            run(x,y,p,q);if(max(abs(p),abs(q))<5.e-15)return;
            double eps=2.e-6;
            run(x+eps,y,a,b);run(x,y+eps,d,e);
            a-=p;b-=q;d-=p;e-=q;
            double det=a*e-b*d;
            x-=eps*(e*p-d*q)/det;y-=eps*(a*q-b*p)/det;
        }
    }
    Bundle shoot(H si,H co,double px,double py,int k,bool rim=false){
        tape.resize(origin);double ix,iy;
        guess(ix,iy,double(si.a),double(co.a),px*double(stop.q.a),py*double(stop.q.a),k);
        J x=variable(ix,N),y=variable(iy,N+1),u=0.,v=si,r=co;
        J h0,h9,h10,fx,fy;
        Bundle out;
        for(int j=0;j<12;j++){
            J h=x*x+y*y,q=r-c[j]*(u*x+v*y),disc=q*q-c[j]*c[j]*h;
            require(q.v.a>0.,8);
            J cosi=root(disc),L=c[j]*h/(q+cosi);
            x=x+L*u;y=y+L*v;
            if(j==5){fx=x-stop*H(px);fy=y-stop*H(py);}
            if(rim){
                if(j==0)h0=root(x*x+y*y);
                if(j==9)h9=root(x*x+y*y);
                if(j==10)h10=root(x*x+y*y);
            }
            H m=n[k][j]/n[k][j+1];
            J dz=L*r,p=root(J(1.)-(J(1.)-disc)*(m*m))-cosi*m;
            u=u*m-p*c[j]*x;v=v*m-p*c[j]*y;
            r=r*m+p*(J(1)-c[j]*dz);
            J move=(t[j]-dz)/r;
            if(rim&&j==9)out.vy=(x*u+y*v).v;
            require(r.v.a>0.,9);
            x=x+u*move;y=y+v*move;
        }
        // A single preconditioned Newton-map box proves existence, uniqueness
        // in that box, and nonsingularity of the aim equation for all parameters.
        I a=fx.d[N],b=fx.d[N+1],c1=fy.d[N],d=fy.d[N+1];
        double det=a.a*d.a-b.a*c1.a;
        I U=d.a/det,V=-b.a/det,S=-c1.a/det,T=a.a/det;
        I m00=I(1)-(U*a+V*c1),m01=-(U*b+V*d);
        I m10=-(S*a+T*c1),m11=I(1)-(S*b+T*d);
        double L=max(nextv(m00.mag()+m01.mag()),nextv(m10.mag()+m11.mag()));
        require(L<1.,10);
        derivative=max(derivative,L);
        I F=tod(fx.q),G=tod(fy.q);
        for(int j=0;j<N;j++){
            I dx(-w[j],w[j]);
            F=F+fx.d[j]*dx;G=G+fy.d[j]*dx;
        }
        I W=I(-w[N],w[N]);
        double Kx=(U*F+V*G+m00*W+m01*W).mag();
        double Ky=(S*F+T*G+m10*W+m11*W).mag();
        double ratio=nextv(max(Kx,Ky)/w[N]);
        relative=max(relative,ratio);
        require(ratio<1.,11);
        counter++;
        // Also enclose the root displacement at the exact reference prescription.
        I invdet=(a*d-b*c1).inv();
        I X=(tod(fy.q)*b-tod(fx.q)*d)*invdet;
        I Y=(tod(fx.q)*c1-tod(fy.q)*a)*invdet;
        root_error=max(root_error,max(X.mag(),Y.mag()));
        if(!rim)aim_hull(fx,fy,X,Y,invdet);
        auto bound=[&](const J&z){
            I dx=(z.d[N]*d-z.d[N+1]*c1)*invdet;
            I dy=(z.d[N+1]*a-z.d[N]*b)*invdet;
            Bound result(z.q+tor(z.d[N]*X+z.d[N+1]*Y));
            for(int j=0;j<N;j++)result.d[j]=z.d[j]-dx*fx.d[j]-dy*fy.d[j];
            if(!rim)pull(result,z,fx,fy,dx,dy,out.records);
            return result;
        };
        out.x=bound(x);out.y=bound(y);
        if(rim){
            out.r0=bound(h0);out.r9=bound(h9);out.r10=bound(h10);
            out.s0=h0.v;out.s9=h9.v;out.s10=h10.v;
        }
        return out;
    }
};
J radius(const Bound&b,I interval){
    J x(b.q);x.v=interval;
    copy(b.d,b.d+N,x.d);x.tighten();
    return x;
}
} // namespace
extern "C" int lower(const double*p,const double*glass,const double*angles,const double*nodes,int count,
                     const double*width,const double*multipliers,const double*rim,double*out){
    try{
        require(fegetround()==FE_TONEAREST,15);
        copy(width,width+K,w);require(w[N]==w[N+1]&&w[N]>0.,16);
        tape.clear();Camera model;model.start(p,glass);origin=tape.size();
        H total=0.;
        for(int i=0;i<count;i++)total=total+H(nodes[3*i+2]);
        Bound score;H remainder=0.;
        for(int field=0;field<5;field++){
            const double*t=angles+field*4;
            H err(-1.e-29,1.e-29),si=H(t[0])+H(t[1])+err,co=H(t[2])+H(t[3])+err;
            vector<Bundle> rays;rays.reserve(3*count);
            H mx=0.,my=0.;
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                auto a=model.shoot(si,co,nodes[3*i],nodes[3*i+1],k);
                rays.push_back(move(a));
                H wt=H(nodes[3*i+2])/(H(3)*total);
                mx=mx+rays.back().x.q*wt;my=my+rays.back().y.q*wt;
            }
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                const auto&a=rays[k*count+i];
                H wx=a.x.q-mx,wy=a.y.q-my;
                H wt=H(nodes[3*i+2])*H(200000)/(H(3)*total);
                score.q=score.q+(wx*wx+wy*wy)*wt;
                I vx=tod(wx*wt*H(2)),vy=tod(wy*wt*H(2));
                double loss=0.;
                for(const auto&b:a.records){
                    double m=(vx*b.x+vy*b.y).mag();
                    loss=nextv(loss+nextv(m*b.radius));
                }
                remainder=remainder+H(loss)+H(vx.mag())*H(a.x.remainder)+H(vy.mag())*H(a.y.remainder);
                for(int j=0;j<N;j++)score.d[j]=score.d[j]+vx*a.x.d[j]+vy*a.y.d[j];
            }
        }
        int offset=0;
        auto pair=[&](H x){I u=tod(x);out[offset++]=u.a;out[offset++]=u.b;};
        pair(score.q/H(625));
        Bundle front,rear;
        int id0=-1,id9=-1,idx=0;

        for(int field=0;field<5;field++){
            auto t=angles+field*4;
            H err(-1.e-29,1.e-29),si=H(t[0])+H(t[1])+err,co=H(t[2])+H(t[3])+err;
            for(int k=0;k<3;k++)for(int direction=0;direction<2;direction++){
                double px=rim[direction*2],py=rim[direction*2+1];
                auto a=model.shoot(si,co,px,py,k,true);
                if(id0<0||a.r0.q.a>front.r0.q.a){id0=idx;front=a;}
                if(id9<0||a.r9.q.a>rear.r9.q.a){id9=idx;rear=a;}
                ++idx;
            }
        }
        out[offset++]=id0;out[offset++]=id9;out[offset++]=rear.vy.a;out[offset++]=rear.vy.b;
        require(rear.vy.a>0.,12);
        J r0=radius(front.r0,front.s0),r9=radius(rear.r9,rear.s9);
        auto&c=model.c;auto&t=model.t;
        require(c[0].v.a>c[1].v.b&&c[9].v.a>c[10].v.b,13);
        J edge0=t[0]+sag(c[1],r0)-sag(c[0],r0)-J(1);
        J edge9=t[9]+sag(c[10],r9)-sag(c[9],r9);
        J margins[]={edge0,t[5],edge9,t[10]-J(2),t[11]-J(10),J(80)-model.track,
                     model.efl-J(49.5),J(H(102)/H(25))-model.fno};
        pair(r0.q);pair(r9.q);
        for(int j=0;j<8;j++){
            pair(margins[j].q);require(multipliers[j]>=0,14);
            score.add(Bound(margins[j]),H(-multipliers[j]));
        }
        pair(score.q/H(625));
        H loss=remainder;
        for(int i=0;i<N;i++)loss=loss+H(score.d[i].mag())*H(w[i]);
        pair(loss/H(625));pair((score.q-loss)/H(625));
        out[offset++]=model.root_error;out[offset++]=model.derivative;
        out[offset++]=model.relative;out[offset++]=model.counter;
        for(int i=0;i<N;i++){out[offset++]=score.d[i].a;out[offset++]=score.d[i].b;}
        pair(remainder/H(625));return offset;
    }catch(const Fail&e){return -e.code;}
}
