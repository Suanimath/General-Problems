// Chief-ray enclosure for the d line of a centered spherical lens.
// Only basic binary64 operations and sqrt. Compile with IEEE operations and no contraction.
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <cfenv>
#include <array>
#include <vector>
using std::min;using std::max;
static_assert(std::numeric_limits<double>::is_iec559);
struct Retry {};
inline double lo(double x){if(!std::isfinite(x))throw Retry{};return std::nextafter(x,-INFINITY);}
inline double hi(double x){if(!std::isfinite(x))throw Retry{};return std::nextafter(x, INFINITY);}
struct I{
 double l,u;
 I(double a=0.):l(a),u(a){}
 I(double a,double b):l(a),u(b){}
 double mag()const{return max(std::abs(l),std::abs(u));}
};
I operator+(I a,I b){return {lo(a.l+b.l),hi(a.u+b.u)};}
I operator-(I a){return {-a.u,-a.l};}
I operator-(I a,I b){return a+(-b);}
I operator*(I a,I b){
 double x=a.l*b.l,y=a.l*b.u,z=a.u*b.l,w=a.u*b.u;
 return {lo(min(min(x,y),min(z,w))),hi(max(max(x,y),max(z,w)))};
}
I inv(I a){if(a.l<=0&&a.u>=0)throw Retry{};return {lo(1./a.u),hi(1./a.l)};}
I operator/(I a,I b){return a*inv(b);}
I root(I a){if(a.l<=0)throw Retry{};return {lo(std::sqrt(a.l)),hi(std::sqrt(a.u))};}
struct V{I x,d;V(I a={},I b={}):x(a),d(b){}};
V operator+(V a,V b){return {a.x+b.x,a.d+b.d};}
V operator-(V a,V b){return {a.x-b.x,a.d-b.d};}
V operator*(V a,V b){return {a.x*b.x,a.x*b.d+a.d*b.x};}
V operator/(V a,V b){I r=inv(b.x),v=a.x*r;return {v,(a.d-v*b.d)*r};}
V sq(V a){return a*a;}
V root(V a){I q=root(a.x);return {q,a.d/(2.*q)};}
struct Surface {I c,d,n,r;};
struct Values {V slope,height;};
struct System {
 int stop;std::vector<Surface> s;I f,limit;
 I before(int j)const{return j?s[j-1].n:I(1.);}
 // The stop vertex is exactly on axis and its normal is axial. The
 // reduced sine p=n sin(angle) passes unchanged through that interface.
 V branch(V p,int sign)const{
  bool back=sign<0;
  I n=back?before(stop):s[stop].n;
  V v=p*V(I(sign)/n);
  V w=root(V(1.)-sq(v));
  if(back&&stop==0)return (V(0.)-v)/w;
  V prior=V(back?s[stop-1].d:s[stop].d)/w;
  V y=prior*v;
  for(int j=stop+sign;j>=0&&j<int(s.size());j+=sign){
   I m=back?before(j):s[j].n;
   V c(I(sign)*s[j].c),tau(n/m);
   V b=w-c*y*v;
   if(b.x.l<=0)throw Retry{};
   V inc=root(sq(b)-sq(c*y));
   V L=c*sq(y)/(b+inc);
   V Y=y+v*L,Z=w*L;
   if(Y.x.mag()>s[j].r.l)throw Retry{};
   // Allow a tangent plane at the first vertex; its sag is nonnegative.
   bool touch=(!back&&j==stop+1&&s[stop].d.l==0.&&c.x.l>=0.);
   if(!touch&&(prior+L).x.l<0.)throw Retry{};
   V out=root(V(1.)-sq(tau)*(V(1.)-sq(inc)));
   V k=out-tau*inc;
   v=tau*v-c*Y*k;
   if((tau*w+(V(1.)-c*Z)*k).x.l<=0.)throw Retry{};
   w=root(V(1.)-sq(v));n=m;
   if(back&&j==0)return (V(0.)-v)/w;
   prior=(V(back?s[j-1].d:s[j].d)-Z)/w;
   y=Y+v*prior;
  }
  if(prior.x.l<0.)throw Retry{};
  return y;
 }
 Values rays(I p)const{return {branch(V(p,1.),-1),branch(V(p,1.),1)};}
};
I tangent(int degrees){
 // Enclose pi and bracket the two alternating series with consecutive partial sums.
 I x=I(3.141592653589793,3.141592653589794)*double(degrees)/180.;
 I a=x,b=1.,sn=a,cs=b;
 for(int i=1;i<=9;i++){
  a=-a*x*x/double((2*i)*(2*i+1));b=-b*x*x/double((2*i-1)*(2*i));
  sn=sn+a;cs=cs+b;
 }
 return I(sn.l,(sn-a).u)/I(cs.l,(cs-b).u);
}
struct Box {double l,u;int depth;};
extern "C" int enclose(int nf,int stop,const double* lens,int degree,int ppm,double pmax,double* q){
 if(std::fegetround()!=FE_TONEAREST||std::nextafter(0.,1.)<=0.||degree<=0||degree>30||pmax<=0.)return -7;
 if(nf<2||stop<0||stop>=nf||ppm<=0)return -7;
 try {
  System S;S.stop=stop;I A=1.,C=0.,n=1.;
  for(int j=0;j<nf;j++){
   const double *g=lens+4*j;
   I c=g[0]==0.?I(0.):inv(I(g[0]));I m=g[2];
   S.s.push_back({c,g[1],m,g[3]});
   C=C-c*(m-n)*A;A=A+C*I(g[1])/m;n=m;
  }
  S.f=-inv(C);S.limit=I(ppm)/1.e6;
  if(S.f.l<=0.)return -7;
  I target=tangent(degree);
  Values final=S.rays(I(pmax));
  q[0]=S.f.l;q[1]=S.f.u;q[2]=target.l;q[3]=target.u;
  q[4]=final.slope.x.l;q[5]=final.slope.x.u;
  if(final.slope.x.l<target.u)return -6;
  std::vector<Box> pending={{0.,pmax,0}};
  q[6]=q[7]=q[8]=q[9]=0.;q[10]=INFINITY;
  while(!pending.empty()){
   Box a=pending.back();pending.pop_back();
   if(++q[6]>2000000)return -5;
   q[7]=max(q[7],double(a.depth));
   double m=(a.l+a.u)*.5;
   try {
    auto v=S.rays(I(a.l,a.u));
    if(v.slope.d.l<=0.)throw Retry{};
    auto c=S.rays(I(m));
    I span=I(a.l,a.u)-I(m);
    bool pass=true;
    for(int sign:{-1,1}){
     // tol f T + sign (h - f T) must be nonnegative; h(0)=T(0)=0.
     I coefficient=(S.limit-double(sign))*S.f;
     I mid=c.height.x*sign+coefficient*c.slope.x;
     I der=v.height.d*sign+coefficient*v.slope.d;
     I bound=mid+span*der;
     if(mid.u<0.&&c.slope.x.u<target.l&&c.slope.x.l>0.){
      I D=c.height.x/(c.slope.x*S.f)-1.;
      q[11]=m;q[12]=c.slope.x.l;q[13]=c.slope.x.u;q[14]=D.l;q[15]=D.u;
      return 2;
     }
     if(bound.l<0.&&!(a.l==0.&&der.l>=0.))pass=false;
    }
    if(pass){q[8]+=1.;q[10]=min(q[10],v.slope.d.l);continue;}
   }catch(const Retry&){}
   if(a.depth>=46||m<=a.l||m>=a.u){q[11]=a.l;q[12]=a.u;return -4;}
   pending.push_back({m,a.u,a.depth+1});pending.push_back({a.l,m,a.depth+1});
   q[9]+=1.;
  }
  return 1;
 }catch(const Retry&){return -3;}
}

