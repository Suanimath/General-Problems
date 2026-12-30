// Three separated elements, measured in mm in (height, optical angle).
// Replace an isolated pair by a singlet, then split its neighbour. A reflection
// of the entire directed module covers the physically reversed operation.
// The identities are paraxial. Real propagation and the shared-stop tests
// belong to the caller and must be applied even at exact matrix closure.
#define O6F __device__ __forceinline__
struct O6Matrix {
   double a,b,c,d;
   O6F void reset(){a=d=1.;b=c=0.;}
   O6F void lens(double p){c-=p*a;d-=p*b;}
   O6F void space(double h){a+=h*c;b+=h*d;}
   O6F void pre(double h){b+=h*a;d+=h*c;}
   O6F double error(const O6Matrix&y)const{
      return fmax(fmax(fabs(a-y.a),fabs(b-y.b)),fmax(fabs(c-y.c),fabs(d-y.d)));
   }
};
struct O6Three {
   double c[6],t[5],index[9];
   int id[3];
   O6F void turn(){
       for(int k=0;k<3;k++){
          double x=c[k];c[k]=-c[5-k];c[5-k]=-x;
          double y=index[k];index[k]=index[k+6];index[k+6]=y;
       }
       int j=id[0];id[0]=id[2];id[2]=j;
       for(int k=0;k<2;k++){double x=t[k];t[k]=t[4-k];t[4-k]=x;}
   }
   O6F double petz(int from=0,int to=2)const{
       double v=0.;
       for(int k=from;k<=to;k++){
          double n=index[3*k+1];v+=(n-1.)*(c[2*k]-c[2*k+1])/n;
       }
       return v;
   }
   O6F O6Matrix map(int w,int from=0,int to=2)const{
       O6Matrix m;m.reset();
       for(int i=from;i<=to;i++){
           double n=index[3*i+w];
           m.lens((n-1.)*c[2*i]);m.space(t[i*2]/n);
           m.lens((1.-n)*c[2*i+1]);if(i<to)m.space(t[i*2+1]);
       }
       return m;
   }
   O6F double length()const{return t[0]+t[1]+t[2]+t[3]+t[4];}
   O6F void replace(int h,int identity,const double*n){
       id[h]=identity;
       for(int k=0;k<3;k++)index[3*h+k]=n[k];
   }
};
struct O6Reflow {
   O6Matrix M,N;
   O6Three z;
   double target,u,v,h,x,y,l,price,right;
   // Merge original first two, holding both end principal planes fixed,
   // except for explicit exterior offset x. An allowable y can be negative.
   O6F bool collapse(const O6Three&orig,double delta,double outer=0.){
       x=delta;M=orig.map(1,0,1);N=orig.map(1,2,2);
       // A positive right spacer is paid by the split singlet. For a
       // negative spacer the caller checks available exterior air.
       right=outer;N.space(-outer);
       double n=z.index[1],T=orig.t[0]+orig.t[1]+orig.t[2];
       double f=1./n-M.d+x*M.c;
       if(!(fabs(f)>1.e-9))return false;
       y=((T-x)/n-M.b+M.a*x)/f;
       double t=T-x-y,w=t/n;
       if(!(t>1.99&&t<68.))return false;
       z.t[0]=t;z.t[1]=orig.t[3]+y;
       z.c[0]=(1.-M.a+y*M.c)/(w*(n-1.));
       z.c[1]=(1.-M.d+x*M.c)/(w*(1.-n));
       target=orig.petz()-z.petz(0,0);
       return fabs(z.c[0])<.65&&fabs(z.c[1])<.65&&(orig.t[4]-right+z.t[1]>4.);
   }
   // l is borrowed space. The newly shared air gap is the original gap+y-l.
   O6F bool lengths(const O6Three&orig,double sigma,double hole,double share){
       double span=orig.t[4]-right+z.t[1]-4.;
       l=4.-orig.t[4]+right+span*sigma;
       z.t[1]-=l;
       N.pre(l);
       if(!(fabs(N.b)>1.e-7))return false;
       double d=l+orig.t[4]-right-4.;
       h=z.t[3]=hole*d;
       z.t[2]=2.+(d-h)*share;
       z.t[4]=2.+(d-h)*(1.-share);
       u=z.t[2]/z.index[4];v=z.t[4]/z.index[7];
       return z.t[1]>=0.&&h>0.;
   }
   // q = V/H, where H=v X, X=u+h-uph. Multiplying the Petzval
   // mismatch by H B leaves a polynomial of degree at most two in p.
   O6F double equation(double p)const{
       double X=u+h*(1.-p*u),H=v*X,V=X+v*(1.-p*u)-N.b;
       double w=1.-h*p;
       double av=(w-p*v)*H-v*V*w,dv=(1.-p*u)*H-X*V;
       double first=p*H*N.b+av-N.a*H,second=V*N.b+dv-N.d*H;
       return first/z.index[4]+second/z.index[7]-target*H*N.b;
   }
   O6F int powers(double*p)const{
       double m=.072,r=equation(0.),plus=equation(m),minus=equation(-m);
       double a=(plus+minus)*.5-r,b=(plus-minus)*.5;
       if(fabs(a)<1.e-17){
          if(fabs(b)<1.e-17)return 0;
          p[0]=-m*r/b;return 1;
       }
       double d=b*b-4.*a*r;
       if(!(d>=0.))return 0;
       double x0=-.5*(b+copysign(sqrt(d),b));
       if(x0==0.){p[0]=0.;return 1;}
       p[0]=m*x0/a;p[1]=m*r/x0;
       return d>0.?2:1;
   }
   O6F bool restore(double p){
       double X=u+h*(1.-p*u);
       if(!(fabs(X)>1.e-7))return false;
       double q=(X+v*(1.-p*u)-N.b)/(v*X);
       double A=1.-h*p-v*(p+q*(1.-h*p)),D0=1.-p*u-q*X;
       double r=(A-N.a)/N.b,s=(D0-N.d)/N.b;
       double n=z.index[4],m=z.index[7];
       z.c[2]=r/(n-1.);z.c[3]=p/(1.-n);
       z.c[4]=q/(m-1.);z.c[5]=s/(1.-m);
       for(int j=2;j<6;j++)if(!(fabs(z.c[j])<.65))return false;
       price=z.petz(1,2)-target;
       return true;
   }
   O6F double closure(const O6Three&orig,int w)const{
       O6Matrix R=z.map(w);R.pre(x);R.space(right);
       return R.error(orig.map(w));
   }
};
#undef O6F
