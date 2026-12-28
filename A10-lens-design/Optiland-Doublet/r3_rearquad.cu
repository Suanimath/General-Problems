// Work in units of the requested d-line focal length. Two glass records,
// fixed entrance faces. S and C refer to the axial and mixed cubic terms.
// Search equations only: direct full-grid validation is a separate step.
struct Forward2 {
    double b,r,T,S,C;
    DEV void fill(const double*c,const double*d,double n){
        double h=1.,B=0.,D=1.;S=0.;C=0.;r=0.;
        for(int j=0;j<2;j++){
            double v=j?n:1.,z=j?1.:n;
            double a=r+v*c[j]*h,m=D+v*c[j]*B;
            double p=r-(z-v)*c[j]*h;
            D-=(z-v)*c[j]*B;
            double w=h*(p/(z*z)-r/(v*v));
            S+=w*a*a;C+=w*a*m;
            r=p;h+=d[j]*r/z;B+=d[j]*D/z;
        }
        b=h;T=B/b;
    }
};

struct RearQuad {
    double m,q,N[3],M[3],c[4],d[4],f,e,delta;
    Forward2 L[3];
    DEV void init(const double*gc,const double*glass,const int*pair,int moving){
        f=gc[0];m=glass[3*pair[1]+1];q=m-1.;
        double n=glass[3*pair[0]+1];
        double a=moving?(gc[5]-1.)/(n-1.):1.;
        c[0]=a*gc[1];c[1]=a*gc[2];d[0]=gc[3]*(moving?n/gc[5]:1.);d[1]=gc[4];
        for(int k=0;k<3;k++){
            N[k]=glass[3*pair[0]+k];M[k]=glass[3*pair[1]+k];
            L[k].fill(c,d,N[k]);
        }
        delta=M[0]-M[2];
        e=(L[0].r/L[0].b-L[2].r/L[2].b)/delta-(L[1].r+1.)/(q*L[1].b);
    }
    DEV bool restore(int type,double S,double C,double E,int branch,double& v,double& rootgap){
        Forward2 g=L[1];
        double b=g.b,r=g.r,m2=m*m,m3=m*m2;
        double u=C-g.C-g.T*(S-g.S);
        double A,B,H;
        if(!type){
            A=b*m*(m2+m+1.)*(r+1.);
            B=A*m*(1.-r)-m2*q*q*b*u;
            H=b*m2*m2*(r*r*r+1.)+m2*q*q*(S-g.S);
        }else{
            double k=m*q*b*b*E;
            A=-b*(m2+2.*m)*(r+1.)-k;
            B=b*(m2+2.*m3)*(r*r-1.)-k*(m+m2);
            H=m2*q*q*(g.S-S)-b*m2*m2*(r*r*r+1.)-k*m3;
        }
        double D=B*B-4.*A*H;
        if(!(D>=0.&&fabs(A)>1.e-11))return false;
        double t=-.5*(B+copysign(sqrt(D),B));
        double x=t/A,y=t==0.?0.:H/t;
        v=branch?fmax(x,y):fmin(x,y);
        rootgap=fabs(x-y);
        double base=(v+m2)*(v+m)*(v+m);
        if(!type)d[2]=m*q*b*((m+m2)*(r+1.)*v+m3*(1.-r*r)-m2*q*u)/base;
        else{
            double K=m2*q*q*(g.S-S)+b*(v-m2*r)*(m*r-v)*(m*r-v)-b*base;
            if(fabs(v)<1.e-10)return false;
            d[2]=m*K/(v*base);
        }
        d[3]=b+d[2]*v/m;c[2]=(r-v)/(q*b);c[3]=-(v+1.)/(q*d[3]);
        return isfinite(d[2])&&isfinite(d[3])&&isfinite(c[2])&&isfinite(c[3]);
    }
    DEV double response(int k,double& E,double& slope){
        double R=L[k].r/L[k].b;
        slope=(R-(M[k]-1.)*c[2])/M[k];
        E=-(M[k]-1.)*c[3]*(1.+d[2]*slope)-slope*M[k];
        return (1.+d[2]*slope)/E;
    }
    DEV double color(double& correction,double& slope){
        double Ef,Ec,u,w;
        double fc=response(0,Ef,u)-response(2,Ec,w);
        double R=L[1].r/L[1].b,v=(R-q*c[2])/m;
        double a=(R+1./L[1].b)/q;
        correction=d[2]*((u+w-2.*v)*(a-(R+c[2])/m)-(u-v)*(w-v)*(1.+d[2]*c[3]));
        slope=Ef*Ec/delta;
        return fc;
    }
    DEV void moments(double v,double &S,double &C){
        double b=L[1].b,r=L[1].r,a=(m*r-v)/q,h=-(v+m)/q;
        double u=b*(v/(m*m)-r),w=d[3]*(-1.-v/(m*m));
        S=L[1].S+u*a*a+w*h*h;
        C=L[1].C+u*a*(a*L[1].T+1./b)+w*h*(h*L[1].T+(1.+d[2]*c[3])/b);
    }
    DEV bool signs(){
        double n=N[1],ab=(n-1.)*(M[0]-M[2])-q*(N[0]-N[2]);
        double phi=q*(c[2]-c[3]+q*d[2]*c[2]*c[3]/m);
        return ab*L[1].r<0.&&ab*phi<0.;
    }
    DEV bool loose(){
        return d[2]>.001&&d[2]<40.&&d[3]>.48&&d[3]<40.&&fabs(c[3])<16.&&fabs(c[2])<16.;
    }
};
struct Integrals {
    double score,best,focus,fc,ds,dc,df,penalty;
    DEV bool project(RearQuad&l,const double*nodes,double scale){
        // First calculate common best physical defocus. At the same time
        // project exact real rays onto orthogonalized axial, coma and
        // differential axial-colour modes, all on a unit-focal-length lens.
        double R=6.25/l.f,R2=R*R;
        double energy=0.,cross=0.,norm=0.,rad[4]={},mix[4]={},power[3]={},outer[4]={};
        for(int field=0;field<3;field++){
            double angle=field*.0261799387799149437,sa=sin(angle),ca=cos(angle);
            double E=0.,H=0.,L=0.,my=0.,mv=0.;
            for(int k=0;k<3;k++){
                double eta[4]={1./l.N[k],l.N[k],1./l.M[k],l.M[k]};
                for(int j=0;j<6;j++){
                    const double*p=nodes+3*j;
                    double x=R*p[0],y=R*p[1],w=p[2]/3.;
                    Ray r={x,y,0.,sa,ca};
                    for(int j=0;j<4;j++)if(!pass(r,l.c[j],l.d[j],eta[j],outer[j]))return false;
                    double a=r.x,b=r.y-sa/ca,dx=r.l/r.n,dy=r.m/r.n;
                    my+=w*b;mv+=w*dy;
                    E+=w*(a*a+b*b);H+=w*(a*dx+b*dy);L+=w*(dx*dx+dy*dy);
                    double v=x*x+y*y,t=v-2.*R2/3.;
                    double rx=x*t,ry=y*t,ux=2.*sa*x*y,uy=sa*(v+2.*y*y-R2);
                    rad[0]+=w*(a*rx+b*ry);rad[1]+=w*(dx*rx+dy*ry);rad[2]+=w*(rx*rx+ry*ry);
                    mix[0]+=w*(a*ux+b*uy);mix[1]+=w*(dx*ux+dy*uy);mix[2]+=w*(ux*ux+uy*uy);
                    double col=k==0?1.:k==1?0.:-1.;
                    power[0]+=col*w*(a*x+b*y);power[1]+=col*w*(dx*x+dy*y);power[2]+=w*v/3.;
                }
            }
            energy+=E-my*my;cross+=H-my*mv;norm+=L-mv*mv;
        }
        if(!(norm>1.e-9))return false;
        focus=fmax(60./l.f-l.d[3],-cross/norm);
        if(fabs(focus)>.1)return false;
        ds=2.*(rad[0]+focus*rad[1])/rad[2];dc=2.*(mix[0]+focus*mix[1])/mix[2];
        df=(power[0]+focus*power[1])/power[2];
        double r1=1.004*sqrt(fmax(outer[0],outer[1])),r2=1.004*sqrt(fmax(outer[2],outer[3]));
        double rg=fmin(r1,r2);
        if(fmax(fabs(l.c[0]),fabs(l.c[1]))*r1>.998||fmax(fabs(l.c[2]),fabs(l.c[3]))*r2>.998)return false;
        double e1=l.f*(l.d[0]+sag(l.c[1],r1)-sag(l.c[0],r1));
        double e2=l.f*(l.d[2]+sag(l.c[3],r2)-sag(l.c[2],r2));
        double g=l.f*(l.d[1]+sag(l.c[2],rg)-sag(l.c[1],rg));
        penalty=fmax(0.,1.-e1)+fmax(0.,1.-e2)+fmax(0.,-g)+fmax(0.,2.-l.f*l.d[2]);
        score=l.f*1.e3*sqrt(fmax(0.,(energy+focus*(2.*cross+focus*norm))/3.));
        best=score+scale*penalty+1.6*fmax(0.,l.f*fabs(fc)-.10);
        return isfinite(best)&&isfinite(ds)&&isfinite(dc)&&isfinite(df);
    }
};

extern "C" __global__ void quadrear(const double*G,const int*pairs,const double*start,
        const double*nodes,int N,int motion,int type,int iters,double gain,double*result,int*status){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=2*N)return;
    RearQuad l;
    l.init(start,G,pairs+2*(id/2),motion);
    double targetS=start[6],targetC=start[7],E=l.e;
    int branch=id%2;
    double top=1.e30;int checks=0;
    double *out=result+22*id;
    int code=1;
    for(int it=0;it<iters;it++){
        double v,gap;
        if(!l.restore(type,targetS,targetC,E,branch,v,gap))break;
        if(!it)code=2;
        if(!l.loose()||!l.signs())break;
        if(!it)code=3;
        double coeff,slope;
        Integrals w;
        w.fc=l.color(coeff,slope);
        if(!isfinite(w.fc))break;
        if(!w.project(l,nodes,2.))break;
        code=4;checks++;
        double s,c;
        l.moments(v,s,c);
        if(w.best<top){
            top=w.best;
            out[0]=100.*l.c[0]/l.f;out[1]=100.*l.c[1]/l.f;out[2]=100.*l.c[2]/l.f;
            out[3]=.1*l.d[0]*l.f;out[4]=.1*l.d[1]*l.f;out[5]=.1*l.d[2]*l.f;
            out[6]=10.*w.focus*l.f;out[7]=.5;out[8]=l.f-100.;
            out[9]=w.best;out[10]=w.score;out[11]=w.penalty;out[12]=l.f*w.fc;
            out[13]=v;out[14]=s;out[15]=c;out[16]=w.ds;out[17]=w.dc;out[18]=w.df;
            out[19]=it;out[20]=gap;out[21]=fmax(fabs(s-targetS),fabs(type?l.d[2]*v*(v+l.m)/(l.m*l.m*l.q*l.L[1].b*l.L[1].b)-E:c-targetC));
        }
        targetS=s-gain*w.ds;
        targetC=c-gain*w.dc;
        E=l.e-coeff-(w.fc-gain*w.df)*slope;
    }
    status[id]=code==4?3+checks:code;
}

