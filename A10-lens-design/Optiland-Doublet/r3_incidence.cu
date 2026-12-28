// Lift fixed on-axis targets to (x,r,v) plus a spacing line. Derivative
// bracketing is for search, not for counting real roots in a certificate.
namespace incidence {
struct Q3 {double a,b,c;};
HD void cube(double*h,double w,Q3 a,Q3 b){
    double y[5]={b.a*b.a,2.*b.a*b.b,b.b*b.b+2.*b.a*b.c,2.*b.b*b.c,b.c*b.c};
    for(int j=0;j<5;j++){
        h[j]+=w*a.a*y[j];h[j+1]+=w*a.b*y[j];h[j+2]+=w*a.c*y[j];
    }
}
HD Q3 operator*(double a,Q3 q){return {a*q.a,a*q.b,a*q.c};}
HD Q3 operator+(Q3 l,Q3 r){return {l.a+r.a,l.b+r.b,l.c+r.c};}
HD Q3 operator-(Q3 l,Q3 r){return {l.a-r.a,l.b-r.b,l.c-r.c};}
HD double dot(Q3 u,Q3 v){return u.a*v.a+u.b*v.b+u.c*v.c;}
HD double horner(Q3 t,double x){return t.a+x*(t.b+x*t.c);}
HD Q3 prod(double a,double b,double c,double d){return {a*c,a*d+b*c,b*d};}
HD void quartic(Q3 u,Q3 D,double w,double*t){
    double a=u.b*D.a-u.a*D.b,b=2.*(u.c*D.a-u.a*D.c),c=u.c*D.b-u.b*D.c;
    t[0]+=w*u.a*a;
    t[1]+=w*(u.a*b+u.b*a);
    t[2]+=w*(u.a*c+u.b*b+u.c*a);
    t[3]+=w*(u.b*c+u.c*b);
    t[4]+=w*u.c*c;
}
HD bool half(double y,double dy,double low,double&l,double&h){
    if(!dy)return y>=low;
    if(dy>0.)l=fmax(l,(low-y)/dy);
    else h=fmin(h,(low-y)/dy);
    return l<=h;
}
struct Lift {
    double n,m,q,x,E,a,b,U,chrom,sphere,lateral,coma,vc;
    Q3 y;
    HD bool poly(const double*ini,const double*N,const double*M,double*coef){
        n=N[1];m=M[1];vc=(n-1.)/(N[0]-N[2]);q=vc*(M[0]-M[2])/(m-1.);
        x=ini[0];E=ini[1];b=ini[2];U=ini[3];
        chrom=ini[4];sphere=ini[5];lateral=ini[6];coma=ini[7];
        a=1.+x*E;
        double k=q*b-a;
        if(fabs(k)<1.e-9||!(a>.005&&b>.005))return false;
        y={(chrom-x*x*E/n-q*b)/k,-q*U/k,-q*U/(m*k)};
        Q3 one={1.,0.,0.},v={0.,1.,0.};
        double z=x/(1.-n);
        for(int i=0;i<7;i++)coef[i]=0.;
        coef[0]=z*z*x/(n*n)-sphere;
        cube(coef,a/sqr(n-1.),y-(x/(n*n))*one,n*y-x*one);
        cube(coef,b/sqr(m-1.),(1./(m*m))*v-y,m*y-v);
        cube(coef,-1./sqr(m-1.),{b,U+b/(m*m),U/(m*m)},{m,1.,0.});
        return true;
    }
    HD bool select(double r,double v,double&ew,double&gw,double&uw,double&value,double&tc,int mode){
        double g=(b-a)/r,A=b+U*v;
        ew=E;gw=g;uw=U;value=0.;tc=0.;
        if(mode==0)return true;
        double i0=x/(1.-n),i1=(n*r-x)/(n-1.),i2=(m*r-v)/(m-1.),i3=-(m+v)/(m-1.);
        double d0=x/(n*n),d1=r-d0,d2=v/(m*m)-r,d3=-1.-v/(m*m);
        V2 W={q*(1.+v/m),i3*i3*d3};
        V2 B=W+V2{q*(r-v/m),i2*i2*d2};
        V2 H=B+V2{x/n-r,i1*i1*d1};
        V2 K={chrom+x/n,sphere-i0*i0*d0};
        V2 T={lateral,coma-(i0*d0+i1*d1+i2*d2+i3*d3)};
        double P=r*v*det(B,W),Q=v*x*det(W,H),R=x*r*det(H,B);
        double s=fmax(fabs(P),fmax(fabs(Q),fabs(R)));
        if(!(s>1.e-12))return false;
        P/=s;Q/=s;R/=s;
        double da=x*P,db=da+r*Q;
        Q3 D=prod(a,da,b,db);
        Q3 N=prod(E,P,b,db),G=prod(g,Q,b,db),J=prod(U,R,a+v*g,da+v*Q);
        Q3 F=K.a*N+B.a*G+W.a*J-T.a*D;
        Q3 C=K.b*N+B.b*G+W.b*J-T.b*D;
        double lo=-2.0,hi=2.0;
        if(!half(E,P,.010/n,lo,hi)||!half(g,Q,1.e-9,lo,hi)||!half(U,R,.010/m,lo,hi)
          ||!half(a,da,.01,lo,hi)||!half(b,db,.01,lo,hi)||!half(A,db+v*R,.57,lo,hi))return false;
        double st[7]={},roots[6];
        double rho=6.25/100.999997;
        double weight=1.5/sqr(vc*rho*rho);
        quartic(F,D,weight,st);quartic(C,D,1.,st);
        int count=real6(st,lo,hi,roots);
        value=1.e30;
        for(int h=-2;h<count;h++){
            double l=h==-2?lo:h==-1?hi:roots[h],d=horner(D,l);
            double val=(weight*sqr(horner(F,l))+sqr(horner(C,l)))/(d*d);
            if(val<value){value=val;tc=l;}
        }
        ew+=tc*P;gw+=tc*Q;uw+=tc*R;
        return value<1.e27;
    }
    HD bool record(double v,int mode,const double*N,const double*M,const double*nodes,double*out,bool debug=false){
        double r=horner(y,v);
        if(!(fabs(r)<45.&&fabs(r)>1.e-9&&(q-1.)*r<0.))return false;
        double e,g,u,sm,h;
        if(!select(r,v,e,g,u,sm,h,mode))return false;
        double aa=1.+x*e,bb=aa+r*g,A=bb+v*u;
        if(!(aa>.005&&bb>.005&&A>.55&&A<20.&&e*n>.005&&u*m>.005&&g>=-1.e-12))return false;
        double f=100.999997;
        double c[4]={x/((1.-n)*f),(r-x)/((n-1.)*aa*f),(r-v)/((m-1.)*bb*f),-(1.+v)/((m-1.)*A*f)};
        double d[4]={e*n*f,fmax(0.,g*f),u*m*f,A*f};
        double phi=(m-1.)*(c[2]-c[3]+(m-1.)*d[2]*c[2]*c[3]/m);
        if(!(phi*r>0.))return false;
        double fc=bfd6(c,d,N[0],M[0])-bfd6(c,d,N[2],M[2]);
        if(!(fabs(fc)<.8))return false;
        double cost,D,penalty,plain;
        if(!profile3(N,M,c,d,c[0]>=0.,nodes,4.,cost,D,penalty,plain))return false;
        cost+=1.6*fmax(0.,fabs(fc)-.1);
        if(!(cost<out[0]))return false;
        out[0]=cost;out[1]=plain;out[2]=fc;out[3]=r;out[4]=v;out[5]=sm;out[6]=h;
        out[7]=100.*c[0];out[8]=100.*c[1];out[9]=100.*c[2];
        out[10]=.1*d[0];out[11]=.1*d[1];out[12]=.1*d[2];
        out[13]=10.*D;out[14]=.5;out[15]=f-100.;out[16]=c[0]>=0.?10.:0.;
        out[17]=e;out[18]=g;out[19]=u;out[20]=aa;out[21]=bb;out[22]=A;out[23]=x;
        return true;
    }
};
}

extern "C" __global__ void dualaxis(const double*G,const int*P,const double*params,const double*nodes,
          int B,int shared,int count,int debug,double*out,int*stats,double*test){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B)return;
    const double *N=G+3*P[2*id],*M=G+3*P[2*id+1];
    double z[7],roots[6];
    incidence::Lift elem;
    bool ok=elem.poly(params+(shared?0:8*id),N,M,z);
    int nr=ok?real6(z,-18.,18.,roots):0;
    if(debug){
        double*t=test+14*id;
        for(int k=0;k<7;k++)t[k]=ok?z[k]:0.;
        for(int k=0;k<nr;k++)t[7+k]=roots[k];
        t[13]=nr;
    }
    for(int j=0;j<count;j++){
        double*p=out+24*(count*id+j);p[0]=1.e30;
        int num=0;
        for(int k=0;k<nr;k++){
            double rec[24];rec[0]=1.e30;
            if(elem.record(roots[k],j,N,M,nodes,rec)){
                num++;
                if(rec[0]<p[0])for(int l=0;l<24;l++)p[l]=rec[l];
            }
        }
        stats[(count*id+j)*2]=nr;stats[(count*id+j)*2+1]=num;
    }
}

