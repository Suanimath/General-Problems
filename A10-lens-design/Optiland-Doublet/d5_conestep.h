// Real Laurent chart. Geometric quantities use f as the length unit.
// 'p' in the Python coordinate array is redundant during fixed-f search.
// No primary or secondary spectral wavelength is interpolated.
struct Axis6 {
    const double*lens,*goal;double f;
    D5 void vector(const double*a,double*r) const {
        double u=a[0],h=a[1],t=a[2],w=a[3],k=a[4],A=a[5],n=lens[1],m=lens[4];
        double x=(h-u)/t,z=(u*A-w)/k,v=(1.+t)*u/h,D=(1.+t)*w/h-1.;
        double y=(u+z*D)/w,v4=(w-k-A*D)/(w*A);
        double an=n-1.,am=m-1.;
        double w1=-x/(n*n),w2=h/u*(x/(n*n)-u),w3=w/u*(u-z/(m*m)),w4=A*(z/(m*m)+1.);
        double a1=-x/an,a2=(n*u-x)/an,a3=(m*u-z)/am,a4=-(m+z)/am;
        double b2=(n*v-1.)/an,b3=(m*v-y)/am,b4=(m*v4-y)/am;
        double s=w1*a1*a1+w2*a2*a2+w3*a3*a3+w4*a4*a4-goal[0];
        double q=w1*a1+w2*a2*b2+w3*a3*b3+w4*a4*b4-goal[1];
        double e=w1+w2*b2*b2+w3*b3*b3+w4*b4*b4-goal[2];
        double p=(-x-u*(u-x)/h)/n+(u*(u-z)/w+(1.+z)/A)/m-goal[3];
        r[0]=-s/(2.*f*f);r[1]=-q/(2.*f);r[2]=-e-.5*p;r[3]=-e;
        double H=h/u,g=(w-h)/(u*u),ell=(m+z)*k/u,delta=(u-z)*(m+z)*k/w;
        double o[2],c[2];
        for(int j=0;j<2;j++){
            double N=lens[2*j],M=lens[2*j+3];
            double al=(N-1.)/an,be=(N-n)/(N*an),r0=(M-1.)/am,gam=(m-M)/am;
            double hn=H+be*(H-1.),bn=(n/N)*t/u;
            double pn=al*(u+be*x*(v-1.)),vn=v+be*(v-1.);
            double h1=1.+u-r0*delta/M;
            o[j]=H*pn-u*hn+gam*(h1*(hn+g*pn)+ell*pn/M)-goal[4+2*j];
            c[j]=f*(H*vn-u*bn+gam*(h1*(bn+g*vn)+ell*vn/M)-goal[5+2*j]);
        }
        r[4]=o[0]-o[1];r[5]=o[0]+o[1];r[6]=c[0]-c[1];r[7]=c[0]+c[1];
        for(int j=0;j<8;j++)r[j]*=goal[8+j];
    }
    D5 double value(const double*a)const{
        double v[8];vector(a,v);double Q=0.;
        for(int j=0;j<8;j++)Q+=v[j]*v[j];
        return Q;
    }
    D5 void restrict6(double e,double d,double&lo,double&hi)const{
        if(d>0.)lo=fmax(lo,1.-e/d);
        if(d<0.)hi=fmin(hi,1.-e/d);
    }
    D5 void interval(const double*a,int mask,double&lo,double&hi)const{
        double u=a[0],h=a[1],t=a[2],w=a[3],k=a[4],A=a[5];
        double mt=2.*u/(lens[1]*f),mk=2.*u/(lens[4]*f);
        double s=u>0.?1.:-1.,o=A*w>0.?1.:-1.;
        if((mask&5)!=5)restrict6(s*(t-mt),s*((mask&4?t:0.)-(mask&1?mt:0.)),lo,hi);
        if((mask&17)!=17)restrict6(s*(k-mk),s*((mask&16?k:0.)-(mask&1?mk:0.)),lo,hi);
        if((mask&10)!=10)restrict6(w-h,(mask&8?w:0.)-(mask&2?h:0.),lo,hi);
        if((mask&56)!=56)restrict6(o*(w+A-k),o*((mask&8?w:0.)+(mask&32?A:0.)-(mask&16?k:0.)),lo,hi);
        if(lo>1.)lo=1.;
        if(hi<1.)hi=1.;
    }
    D5 double step(double*a,int mask,int degree,int neg,const double*table,double ratio,double best,int&nr)const{
        double lo=1./ratio,hi=ratio;interval(a,mask,lo,hi);
        if(hi-lo<2.e-11)return best;
        double coeff[7][8],r[8],y[6];
        const double*rows=table+7;
        double e[13],p[13],candidates[14];
        for(int i=0;i<=degree;i++)for(int j=0;j<8;j++)coeff[i][j]=0.;
        for(int d=0;d<=degree;d++){
            double x=lo+table[d]*(hi-lo),gain=1.;
            for(int t=0;t<neg;t++)gain*=x;
            for(int j=0;j<6;j++)y[j]=(mask>>j&1)?a[j]*x:a[j];
            vector(y,r);
            for(int i=0;i<=degree;i++){
                double J=rows[i*7+d]*gain;
                for(int j=0;j<8;j++)coeff[i][j]+=J*r[j];
            }
        }
        int n=2*degree;
        for(int i=0;i<=n;i++)e[i]=0.;
        for(int i=0;i<=degree;i++)for(int j=0;j<=i;j++){
            double dot=0.;
            for(int t=0;t<8;t++)dot+=coeff[i][t]*coeff[j][t];
            e[i+j]+=i==j?dot:2.*dot;
        }
        double choose=1.;
        for(int i=0;i<=n;i++){
            double q=(hi*i-lo*(n-i)-2.*neg*(hi-lo))*e[i];
            if(i<n)q+=lo*(i+1)*e[i+1];
            if(i>0)q-=hi*(n+1-i)*e[i-1];
            p[i]=q/choose;choose=choose*(n-i)/(i+1.);
        }
        int roots=bezroots5(p,n,candidates);nr+=roots;
        candidates[roots]=0.;candidates[roots+1]=1.;
        double take=1.;
        for(int j=0;j<roots+2;j++){
            double x=lo+(hi-lo)*candidates[j];
            for(int r0=0;r0<6;r0++)y[r0]=(mask>>r0&1)?a[r0]*x:a[r0];
            double q=value(y);
            if(q<best){best=q;take=x;}
        }
        for(int j=0;j<6;j++)if(mask>>j&1)a[j]*=take;
        return best;
    }
    D5 void solve(double*x,const int*plan,int stages,const double*tables,double ratio,double*out)const{
        double best=value(x);out[0]=best;int nr=0,taken=0;
        for(int i=0;i<stages;i++){
            int mask=plan[i*3],degree=plan[i*3+1],neg=plan[i*3+2];
            double q=step(x,mask,degree,neg,tables+56*degree,ratio,best,nr);
            if(q<best)taken++;
            best=q;
        }
        out[1]=best;out[2]=nr;out[3]=taken;
    }
};
#ifdef __CUDACC__
extern "C" __global__ void cone_steps6(double*x,const double*L,const double*goal,const int*plan,int k,const double*tables,double ratio,double f,int n,double*out){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
#else
extern "C" void cone_steps6(double*x,const double*L,const double*goal,const int*plan,int k,const double*tables,double ratio,double f,int n,double*out){
    for(int i=0;i<n;i++){
#endif
    Axis6 a{L+6*i,goal,f};
    a.solve(x+6*i,plan,k,tables,ratio,out+i*4);
#ifndef __CUDACC__
    }
#endif
}
