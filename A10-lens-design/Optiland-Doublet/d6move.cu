// Homotopy parameter affects the search alone. The independent trace below
// uses exclusively the physical stop specified by each delivered endpoint.
__device__ double d6gamma=1.;
extern "C" __global__ void phase6(int i,int steps){d6gamma=(double)i/steps;}
extern "C" __global__ void initmove6(int n,const int *mode,int charts,const double *src,
         const double *glass,int bmax,double *x,int *slot,double *g){
    int b=blockDim.x*blockIdx.x+threadIdx.x;
    if(b>=bmax)return;
    int row=b%n,chart=(b/n)%charts,k=mode[chart];
    double *z=x+9*b;
    for(int j=0;j<9;j++)z[j]=src[9*row+j];
    for(int j=0;j<6;j++)g[6*b+j]=glass[6*row+j];
    slot[b]=k;
    if(k==4){
        // Prepare two nonnegative tangent-plane clearances at the first
        // paraxial footprint. Real footprints determine the final inequalities.
        Path p;
        if(p.init(z,g+6*b,4)){
            double h=p.stop;
            double l=fmax(0.,sag(p.c[1],h)),r=fmax(0.,-sag(p.c[2],h));
            double gap=fmax(p.d[1],l+r+.005);
            z[4]=.1*gap;z[7]=.5*(1.+(l-r)/gap);
        }
    }
}
__device__ inline int d6cut(int s){return s==4?2:(s==11?4:(s==10?0:s));}
// Separate first column and field transfer to the stop in reduced angles.
__device__ inline void pupil6(const double*s,const double*g,int m,int w,double &A,double &B){
    double C=0.,D=1.,n=1.; A=1.;B=0.;
    for(int j=0;j<d6cut(m);j++){
        double v=j==0?g[w]:(j==2?g[3+w]:1.);
        double p=s[j]*(v-n);
        C-=p*A;D-=p*B;
        double h=j==3?0.:(m==4&&j==1?s[11]:1.)*s[4+j]/v;
        A+=h*C;B+=h*D;n=v;
    }
}
__device__ inline bool epd6(const double*s,const double*g,int m,double r1,double r2){
    double a,b;pupil6(s,g,m,1,a,b);
    if(!(fabs(s[8]-6.25*fabs(a))<1.e-8&&fabs(a)>.03))return false;
    if(m==0||m==1||m==2||m==3)return true;
    if(m==10)return s[0]>=0.;
    if(m==11)return s[3]<=0.;
    if(m!=4||s[11]<0.||s[11]>1.)return false;
    double h=fmin(s[8],r1),r=fmin(s[8],r2);
    return s[5]*s[11]>=fmax(0.,sag6(s[1],h*h))&&
       s[5]*(1.-s[11])>=fmax(0.,-sag6(s[2],r*r));
}
// Independent absolute-coordinate shots to the chosen stop and the sensor.
// No use of Path, hit, refract or the tangent recursion in the optimizer.
template<bool end> __device__ inline bool shot6(const double *s,const double *g,int mode,int w,
      double ang,double x,double y,double *tgt,double *u,double *v,double *R,double &walk,double &cl){
    double l=0.,m=sin(ang),n=cos(ang),n0=1.,prev=-50.,z=0.;
    y+=prev*m/n;
    for(int j=0;j<4;j++){
        double c=s[j],n1=(j==0?g[w]:(j==2?g[3+w]:1.));
        double dz=prev-z;
        double a=n-c*(x*l+y*m+dz*n),b=c*(x*x+y*y+dz*dz)-2.*dz;
        double disc=a*a-c*b;
        if(!(disc>0.))return false;
        double dist=a>0.?b/(a+sqrt(disc)):(a-sqrt(disc))/c;
        if(!(dist>=0.))return false;
        if(end&&j>0)walk=fmin(walk,dist);
        x+=l*dist;y+=m*dist;prev+=n*dist;
        double nx=-c*x,ny=-c*y,nz=1.-c*(prev-z);
        if(!(nz>0.)||!(fabs(prev-z-sag6(c,x*x+y*y))<2.e-8))return false;
        if(end)R[j]=fmax(R[j],x*x+y*y);
        if(mode==j){
            tgt[0]=x;tgt[1]=y;
            if(!end)return true;
        }
        double ci=nx*l+ny*m+nz*n,eta=n0/n1,t=1.-eta*eta*(1.-ci*ci);
        if(!(ci>0.&&t>0.))return false;
        double ct=sqrt(t),r=ct-eta*ci;
        if(end)cl=fmin(cl,fmin(ci,ct));
        l=eta*l+nx*r;m=eta*m+ny*r;n=eta*n+nz*r;
        if(!(n>0.))return false;
        if((mode==4&&j==1)||(mode==11&&j==3)){
            double flight=(z+(j==1?s[11]*s[5]:0.)-prev)/n;
            tgt[0]=x+l*flight;tgt[1]=y+m*flight;
            if(!end)return true;
            if(!(flight>=0.))return false;
            x=tgt[0];y=tgt[1];prev+=n*flight;walk=fmin(walk,flight);
        }
        n0=n1;z+=s[4+j];
    }
    if(!end||!(z>prev))return false;
    u[0]=l/n;u[1]=m/n;
    v[0]=x+(z-prev)*u[0];v[1]=y+(z-prev)*u[1];
    return isfinite(v[0])&&isfinite(v[1]);
}
__device__ inline bool checkmove6(const double *s,const double *g,int mode,int w,double ang,
        double px,double py,double *u,double *v,double *R,double &walk,double &cl){
    if(mode==0||mode==10)return fixed6(s,g,mode,w,ang,px,py,u,v,R,walk,cl);
    double a,b;pupil6(s,g,mode,w,a,b);
    if(!(fabs(a)>.03))return false;
    double x=px/a,y=(py-b*tan(ang))/a,xy[2],xx[2],yy[2];
    const double h=1.e-5;
    for(int j=0;j<10;j++){
        if(!shot6<false>(s,g,mode,w,ang,x,y,xy,u,v,R,walk,cl))return false;
        double rx=px-xy[0],ry=py-xy[1];
        if(fmax(fabs(rx),fabs(ry))<2.e-12){
            return shot6<true>(s,g,mode,w,ang,x,y,xy,u,v,R,walk,cl)&&
                fmax(fabs(px-xy[0]),fabs(py-xy[1]))<3.e-12;
        }
        if(!shot6<false>(s,g,mode,w,ang,x+h,y,xx,u,v,R,walk,cl)||
           !shot6<false>(s,g,mode,w,ang,x,y+h,yy,u,v,R,walk,cl))return false;
        double ax=(xx[0]-xy[0])/h,bx=(yy[0]-xy[0])/h,ay=(xx[1]-xy[1])/h,by=(yy[1]-xy[1])/h;
        double det=ax*by-bx*ay;
        if(!(fabs(det)>1.e-10))return false;
        x+=(by*rx-bx*ry)/det;y+=(ax*ry-ay*rx)/det;
    }
    return false;
}
// Gather one best traceable endpoint per arm/chart before expensive replay.
// Keep the best feasible BPH5 endpoint in each group as a separate control.
extern "C" __global__ void screenmove6(int N,int L,const double *z,const double *g,const int *mode,
  const double *info,const double *cost,const int *status,double *X,double *G,int *S,
  double *state,int *idx,double *data){
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=L)return;
    int a=h/2,start=a*N,ok=0,alive=0,id=-1;
    double best=1.e90;
    for(int j=start;j<start+N;j++){
        if(h%2&&j!=start+1)continue;
        if(status[j]<1||!(cost[j]<1.e18))continue;
        alive++;
        bool good=info[j*32+27]>=-1.e-8;
        if(good)ok++;
        double key=cost[j]+(good?0.:1.);
        if(key<best){best=key;id=j;}
    }
    idx[h]=id;
    double *p=data+6*h;p[0]=alive;p[1]=ok;
    S[h]=id<0?-1:mode[id];
    if(id<0)return;
    p[2]=info[id*32+26];p[3]=info[id*32+27];p[4]=info[id*32+28];p[5]=info[id*32+16];
    for(int j=0;j<9;j++)X[h*9+j]=z[id*9+j];
    for(int j=0;j<6;j++)G[h*6+j]=g[id*6+j];
    for(int j=0;j<16;j++)state[h*16+j]=info[id*32+j];
}
