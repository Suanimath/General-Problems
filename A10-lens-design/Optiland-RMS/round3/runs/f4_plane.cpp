// Implicit derivatives at the physical stop in the scaled coordinates of f4_kkt.py.
#include <cmath>
#include <algorithm>
#include <limits>
using namespace std;
#ifdef FAST
using T=double;
#else
using T=long double;
#endif
constexpr int N=25;
template<int K>struct Jet{
  T v,d[K];
  Jet(T val=0):v(val),d{}{}
  Jet(T val,int j):Jet(val){d[j]=1;}
  Jet operator+(const Jet&b)const{Jet r(v+b.v);for(int i=0;i<K;i++)r.d[i]=d[i]+b.d[i];return r;}
  Jet operator-(const Jet&b)const{Jet r(v-b.v);for(int i=0;i<K;i++)r.d[i]=d[i]-b.d[i];return r;}
  Jet operator-()const{Jet r(-v);for(int i=0;i<K;i++)r.d[i]=-d[i];return r;}
  Jet operator*(const Jet&b)const{Jet r(v*b.v);for(int i=0;i<K;i++)r.d[i]=v*b.d[i]+d[i]*b.v;return r;}
  Jet operator/(const Jet&b)const{T inv=1/b.v;Jet r(v*inv);for(int i=0;i<K;i++)r.d[i]=(d[i]-r.v*b.d[i])*inv;return r;}
  Jet operator*(T b)const{Jet r(v*b);for(int i=0;i<K;i++)r.d[i]=d[i]*b;return r;}
  Jet operator/(T b)const{return (*this)*(1/b);}
  Jet root()const{Jet r(sqrt(v));T h=T(.5)/r.v;for(int i=0;i<K;i++)r.d[i]=h*d[i];return r;}
};
using D=Jet<N+2>;
using B=Jet<2>;
template<int K>struct Ray{
  Jet<K>x,y,u,v,w;
  void forward(const Jet<K>&c,const Jet<K>&t,T ratio,Jet<K>*r,Jet<K>*ax,Jet<K>*ay,bool end){
    using A=Jet<K>;
    A h=x*x+y*y,s=w-c*(x*u+y*v),d=s*s-c*c*h,b=d.root();
    A l=c*h/(s+b);
    x=x+l*u;y=y+l*v;
    if(ax){*ax=x;*ay=y;}
    if(r)*r=x*x+y*y;
    if(end)return;
    A dz=l*w;
    A p=(A(1)-(A(1)-d)*(ratio*ratio)).root()-b*ratio;
    u=u*ratio-p*c*x;v=v*ratio-p*c*y;w=w*ratio+p*(A(1)-c*dz);
    A dist=(t-dz)/w;
    x=x+u*dist;y=y+v*dist;
  }
};
D sag(const D&c,const D&r){D h=c*r;return h*r/(D(1)+(D(1)-h*h).root());}
struct System{
  D c[12],t[12],height,stop,tancoef,efl,fno,track;
  T ratio[3][12],orig[3][12];
  int face=5,aim=5,last=5;
  T alpha=0;
  D fraction;
  template<class U> U blend(U x,U y) const{return x*(1-alpha)+y*alpha;}
  void set(const T*p,const T*g,int index){
    aim=index;alpha=p[26];face=int(p[27]);last=max(face,aim);
    D targetA=0,targetB=0;fraction=D(p[24],23);
    for(int w=0;w<3;w++)for(int i=0;i<12;i++){
      T glass=g[i/2*3+w];
      ratio[w][i]=i%2?glass:1/glass;orig[w][i]=i%2?1:glass;
    }
    D A=1,Q=0,C=0,W=1;
    for(int i=0;i<12;i++){
      c[i]=(i?D(p[i],i-1):D(p[i]))/100;
      t[i]=(i==11?D(0):D(p[12+i],11+i));
      D P=c[i]*(orig[1][i]-(i?orig[1][i-1]:T(1)));
      C=C-P*A;W=W-P*Q;
      if(i==face){height=A;tancoef=Q;}
      if(i==aim){targetA=A+C*t[i]*fraction;targetB=Q+W*t[i]*fraction;}
      A=A+C*t[i]/orig[1][i];Q=Q+W*t[i]/orig[1][i];
    }
    height=blend(height,targetA);tancoef=blend(tancoef,targetB);
    efl=D(p[28]);fno=D(p[25],24);
    D scale=-efl*C;
    t[11]=-A/C+D(p[23],22)/20;
    stop=height*efl/(fno*2);tancoef=tancoef*scale;
    for(int i=0;i<12;i++){c[i]=c[i]/scale;t[i]=t[i]*scale;track=track+t[i];}
  }
  bool shoot(T si,T co,T px,T py,int k,D&ix,D&iy,D*r){
    D tx=stop*px,ty=stop*py;
    T x=tx.v/height.v,y=(ty.v-tancoef.v*si/co)/height.v;
    T tol=numeric_limits<T>::epsilon()*160;
    bool converged=false;
    for(int step=0;step<12;step++){
      Ray<2> q{B(x,0),B(y,1),B(0),B(si),B(co)};
      B x1,y1,x2,y2;
      for(int j=0;j<=last;j++){
        B a,b;
        q.forward(B(c[j].v),B(t[j].v),ratio[k][j],nullptr,&a,&b,j==last && j!=aim);
        if(j==face){x1=a;y1=b;}
        if(j==aim){
          B L=B(t[j].v*(1-fraction.v))/q.w;
          x2=q.x-L*q.u;y2=q.y-L*q.v;
        }
      }
      q.x=blend(x1,x2);q.y=blend(y1,y2);
      B f=q.x-B(tx.v),h=q.y-B(ty.v);
      if(max(abs(f.v),abs(h.v))<tol){converged=true;break;}
      T det=f.d[0]*h.d[1]-h.d[0]*f.d[1];
      x-=(h.d[1]*f.v-f.d[1]*h.v)/det;y-=(f.d[0]*h.v-h.d[0]*f.v)/det;
    }
    if(!converged)return false;
    Ray<N+2> q{D(x,N),D(y,N+1),D(0),D(si),D(co)};
    D fx,fy;
    D sx,sy;
    for(int j=0;j<12;j++){
      D a,b;
      q.forward(c[j],t[j],ratio[k][j],r?r+j:nullptr,&a,&b,false);
      if(j==face){fx=a;fy=b;}
      if(j==aim){
        D L=t[j]*(D(1)-fraction)/q.w;
        sx=q.x-L*q.u;sy=q.y-L*q.v;
      }
    }
    fx=blend(fx,sx);fy=blend(fy,sy);
    fx=fx-tx;fy=fy-ty;
    T det=fx.d[N]*fy.d[N+1]-fx.d[N+1]*fy.d[N];
    auto eliminate=[&](D&a){
      T sx=(a.d[N]*fy.d[N+1]-a.d[N+1]*fy.d[N])/det;
      T sy=(a.d[N+1]*fx.d[N]-a.d[N]*fx.d[N+1])/det;
      for(int i=0;i<N;i++)a.d[i]-=sx*fx.d[i]+sy*fy.d[i];
    };
    ix=q.x;iy=q.y;eliminate(ix);eliminate(iy);
    if(r)for(int i=0;i<12;i++)eliminate(r[i]);
    return isfinite(ix.v)&&isfinite(iy.v);
  }
};
extern "C" int run(const T*p,const T*g,const T*quad,int m,int face,T margin,T extra,T*out,T*rays){
  System sys;sys.set(p,g,face);
  D total=0,mx[12]{},tmp[12],ix,iy,dist[4];
  int jdist=0;
  if(!(sys.height.v>.06))return 0;
  T H[N][N]={};
  auto add=[&](const D&x,T f){
    for(int l=0;l<N;l++){
      T a=x.d[l]*f;
      for(int z=0;z<=l;z++)H[l][z]+=a*x.d[z];
    }
  };
  T pi=acos(T(-1));
  for(int field:{0,7,10,12,14}){
    T a=pi*field/180,si=sin(a),co=cos(a);
    D sy=0,s2=0;T ref=0;
    if(field){
      if(!sys.shoot(si,co,0.,0.,1,ix,iy,nullptr))return 0;
      dist[jdist++]=iy/(sys.efl*(si/co))-1;
    }
    for(int k=0;k<3;k++)for(int i=-2;i<m;i++){
      bool rim=i<0;
      T x=rim?T(0):quad[3*i],y=rim?T(i==-2?1:-1):quad[3*i+1];
      if(!sys.shoot(si,co,x,y,k,ix,iy,rim?tmp:nullptr))return 0;
      if(rim){
        for(int j=0;j<12;j++)if(tmp[j].v>mx[j].v)mx[j]=tmp[j];
      }else{
        if(k==0&&i==0)ref=iy.v;
        T wt=quad[3*i+2]/3;
        iy=iy-ref;
        *rays++=ix.v;*rays++=iy.v+ref;*rays++=wt;
        add(ix,wt);add(iy,wt);
        sy=sy+iy*wt;
        s2=s2+(ix*ix+iy*iy)*wt;
      }
    }
    add(sy,-1);
    total=total+(s2-sy*sy)*200000;
  }
  int cnt=0;
  auto take=[&](D z){out[cnt++]=z.v;for(int i=0;i<N;i++)out[cnt++]=z.d[i];};
  take(total);
  D r[12],b[12];
  for(int i=0;i<12;i++)r[i]=mx[i].root()*margin+extra;
  for(int i=0;i<12;i+=2)b[i]=b[i+1]=(r[i].v>r[i+1].v?r[i]:r[i+1]);
  for(int i=0;i<12;i++){
    D rad=i==11?b[i]:(b[i].v<b[i+1].v?b[i]:b[i+1]);
    take(sys.t[i]-(i==11?10:i%2?0:2));
    take(i==11?D(1):sys.t[i]+sag(sys.c[i+1],rad)-sag(sys.c[i],rad)-(i%2?0:1));
  }
  take(D(80)-sys.track);take(sys.fraction);take(D(1)-sys.fraction);
  for(int i=0;i<12;i++)take(r[i]);
  for(int i=0;i<12;i++)take(D(.997)-(sys.c[i].v>0?sys.c[i]:-sys.c[i])*b[i]);
  for(int i=0;i<4;i++){take(D(.01995)-dist[i]);take(D(.01995)+dist[i]);}
  D left=sys.stop.v<b[face].v?sys.stop:b[face];
  D right=sys.stop.v<b[face+1].v?sys.stop:b[face+1];
  D tol=D((1.-sys.alpha)*20.-1.e-9);
  take(sys.t[face]*sys.fraction-sag(sys.c[face],left)+tol);
  take(sys.t[face]*(D(1)-sys.fraction)+sag(sys.c[face+1],right)+tol);
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)out[cnt++]=400000*H[max(i,j)][min(i,j)];
  return cnt;
}
