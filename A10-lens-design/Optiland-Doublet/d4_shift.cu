// Sample *physical* pupil conjugates by exact paraxial back substitution.
// World distances mm, y and n*theta. These are proposed seeds only.
// kind 0 rear face, 1 second face, 2 inter-element stop, 3 third face,
// 4 concave entrance, 5 near-first, no contact aliases.
struct Random4 {
    unsigned long long s;
    __device__ double rand(){
        unsigned long long x=(s+=0x9e3779b97f4a7c15ULL);
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        return ((x^(x>>31))>>11)*0x1.0p-53;
    }
    __device__ double logrand(double a,double b){return a*exp(log(b/a)*rand());}
};
__device__ double sig(double x){return x>0.?1.:-1.;}
__device__ double powf2(double x){return x*x;}
extern "C" __global__ void generate(const double*glass,const int *un,int M,int seed,
      int kind,int branch,int pass,int offset,int count,double*X,double*cost,int*status){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    int k=(offset+j)%(M*M),i1=k/M,i2=k%M;
    const double *g=glass+3*un[i1],*l=glass+3*un[i2];
    const double n=g[1],m=l[1],alpha=(g[0]-g[2])/(n-1.),beta=(l[0]-l[2])/(m-1.);
    Random4 rs{(unsigned long long)(seed+13*pass)*0xe237b09fabd27153ULL+(unsigned long long)k};
    double *out=X+12*j;double*value=cost+j;
    *value=1.e100;
    int& test=status[j];test=0;
    if(i1==i2||alpha==beta)return;
    double D=rs.rand()<.54?rs.logrand(.003,1.):rs.logrand(1.,330.);
    double f=rs.rand()<.55?100.99998:99.0001+rs.rand()*1.9998;
    double frac=.5;
    double t=rs.logrand(2.03,720.),p=t/n;
    double u=sig(alpha-beta)*rs.logrand(.0002,.110);
    double h=rs.rand()<.6?-rs.logrand(.04,4.8):rs.logrand(.11,2.);
    double a=rs.logrand(.59,5.);
    double b=rs.logrand(.10,480.);
    double c1=(1.-h)/(p*(n-1.));
    if(kind==1){
        h=-p/D;c1=(1.-h)/(p*(n-1.));
    }

    if(kind>=4){
        D=rs.logrand(.0001,.64);
        c1=-2.*D/(6.25*6.25+D*D);
        h=1.-p*(n-1.)*c1;
        if(kind==5){
            a=rs.logrand(.625,2.8);
            b=rs.logrand(.04,12.);
        }
    }
    double c2=(u/(n-1.)+c1)/h;
    if(branch&1){
        // First isolated power changes sign between F and C.
        double nx=g[2]+(g[0]-g[2])*rs.rand();
        c2=c1/(1.-(nx-1.)*c1*t/nx);
        u=(n-1.)*(c2*h-c1);
    }
    if(!(fabs(c1)<.245&&fabs(c2)<.35&&(alpha-beta)*u>0.))return;
    test=1;
    double e=1.+p*(n-1.)*c2;
    if(kind==2||kind==3){
        frac=kind==3?1.:rs.rand()*.992+.004;
        b=-(D*h+p)/(D*u+e)/frac;
    }
    if(!(b>0.&&b<8.e3))return;
    double y=h+b*u,E=p+b*e;
    double d=rs.logrand(2.05,900.);
    double R=D*y+E;
    if(branch&2){
        // Second in-glass marginal angle changes sign between F and C.
        double r=rs.rand(),nx=g[2]+(g[0]-g[2])*r,mx=l[2]+(l[0]-l[2])*r;
        double hx=1.-t*(nx-1.)*c1/nx,ux=(nx-1.)*(c2*hx-c1);
        double cx=ux/((mx-1.)*(hx+b*ux));
        double w=u-(m-1.)*y*cx;
        if(kind==0)a=y/(1.+R*w);
        else a=y+w*d/m;
    }
    if(kind==0)d=-m*a*R;
    if(!(d>2.&&d<2.e4&&a>.50&&a<100.))return;
    test=2;
    double w=m*(a-y)/d;
    double c3=(u-w)/((m-1.)*y),c4=-(w+1./f)/((m-1.)*a);
    double phi=(m-1.)*(c3-c4+d*(m-1.)*c3*c4/m);
    if(!(fabs(c3)<.35&&fabs(c4)<.35&&u*phi>0.))return;
    test=3;

    double fx[2],aw[2],power[2];
    for(int r=0;r<2;r++){
        double nx=g[2*r],mx=l[2*r];
        double hx=1.-t*(nx-1.)*c1/nx,ux=(nx-1.)*(c2*hx-c1);
        double yy=hx+b*ux,wx=ux-(mx-1.)*c3*yy;
        double ax=yy+d*wx/mx,px=-wx-(mx-1.)*ax*c4;
        fx[r]=ax/px;aw[r]=ax;power[r]=px;
    }
    double fc=fabs(fx[0]-fx[1]);
    if(!isfinite(fc))return;
    test=4;
    bool sign=power[0]>0.&&power[1]>0.&&fx[0]>10.&&fx[1]>10.;
    if(sign)test=5;
    if(fc<.1)test=sign?7:6;
    if(fc<.1&&sign&&fmin(fx[0],fx[1])>52.)test=8;
    // Preserve candidates with small F-C difference even where the d focus is separate.
    double err=powf2(fc)+.1*powf2(.5*(fx[0]+fx[1])-f*a);
    double cost_dis=kind<4?D:.0;
    const double angle=.0524077793;
    double m1=6.25+angle*cost_dis,m2=fabs(h)*6.25+angle*fabs(p+h*cost_dis);
    double m3=fabs(y)*6.25+angle*fabs(E+y*cost_dis),m4=fabs(a)*6.25+angle*fabs(a*(kind==0?0.:E/y+d/(m*y*a)+cost_dis));
    double cap=fmax(fmax(m1,m2)*fmax(fabs(c1),fabs(c2)),fmax(m3,m4)*fmax(fabs(c3),fabs(c4)));
    double crit=powf2(fmax(0.,cap-.8));
    if(test==8 && cap<1.)test=9;
    out[0]=100.*c1;out[1]=100.*c2;out[2]=100.*c3;
    out[3]=.1*t;out[4]=.1*b;out[5]=.1*d;
    out[6]=0.;out[7]=frac;out[8]=f-100.;
    out[9]=D;out[10]=fc;out[11]=cap;
    *value=err+(pass%2?.003:2.)*crit;
}

