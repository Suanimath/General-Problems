// Real spherical optics in a chart regular at zero field and aperture.
// Use epsilon=tau^2, incident transverse momentum = tau*(0,sin(field)),
// n=n_d+epsilon*beta*(n_lambda-n_d), and stop=tau*6.25 mm.
// Storage z[7]=epsilon/2, z[6]=beta, only front stop codes 10 and 0.
    double E=2.*z[7],beta=z[6];
    if((slot!=0&&slot!=10)||E<0.||E>2.||beta<0.||beta>5.)return -6;
    for(int f=0;f<3;f++){
        const double si=sin(.02617993877991494365*f),co=sqrt(1.-E*si*si);
        if(f)tan[f-1]=si/co;
        double my=0.,mv=0.;
        int start=f*6*n;
        for(int k=0;k<3;k++)for(int j=0;j<n;j++){
            double X=P[3*j]*6.25,Y=P[3*j+1]*6.25;
            double ux=0.,uy=si;
            double du=0.,dv=0.,dx=-si*si/(1.+co)*X,dy=-si*si/(1.+co)*Y;
            if(slot==0){
                const double r0=X*X+Y*Y,h=1.-E*c[0]*c[0]*r0;
                if(!(h>0.))return -2;
                dy-=si*c[0]*r0/(1.+sqrt(h));
            }
            const double am=X*si;
            double prev=slot==10?0.:50./co;
            for(int i=0;i<4;i++){
                const double nd=l.N[1][i],md=l.N[1][i+1],ci=c[i];
                const double dn=beta*(l.N[k][i]-nd),dm=beta*(l.N[k][i+1]-md);
                const double a=nd+E*dn,b=md+E*dm;
                const double x=X+E*dx,y=Y+E*dy,p=ux+E*du,q=uy+E*dv;
                const double kx=p+ci*x,ky=q+ci*y;
                const double rr=kx*kx+ky*ky+E*ci*ci*am*am;
                const double iw=a*a-E*rr,ow=b*b-E*rr,pr=p*p+q*q;
                if(!(iw>1.e-10&&ow>1.e-10&&a*a-E*pr>1.e-8))return -3;
                const double ga=sqrt(iw),gb=sqrt(ow),w=sqrt(a*a-E*pr);
                const double de=dm-dn+rr*(1./(a+ga)-1./(b+gb));
                const double dw=dn-pr/(w+a),q0=(md-nd)/nd;
                const double dq=(de-q0*dw)/w,g=q0+E*dq;
                const double den=a*a-E*(kx*p+ky*q)+w*ga;
                if(!(den>0.))return -3;
                const double t=ci*(x*x+y*y)/den;
                if(!(1.-E*ci*t>1.e-6))return -3;
                const double rx=(x+E*p*t)/w,ry=(y+E*q*t)/w;
                const double ax=q0*dx+dq*x+g*p*t,ay=q0*dy+dq*y+g*q*t;
                const double lx=q0*X,ly=q0*Y;
                ux-=ci*lx;uy-=ci*ly;
                du-=ci*ax;dv-=ci*ay;
                X+=lx;Y+=ly;dx+=ax;dy+=ay;
                const double pu=ux+E*du,pv=uy+E*dv;
                if(!(w+(gb-ga)*(1.-E*ci*t)>.012*b))return -3;
                if(!(b*b>E*(pu*pu+pv*pv)))return -3;
                cl=min(cl,min(ga/a,gb/b));
                r[i]=max(r[i],E*(rx*rx+ry*ry));
                walk=min(walk,prev+E*t*a/w);
                prev=(d[i]-E*t)*b/sqrt(b*b-E*(pu*pu+pv*pv));
                const double len=i<3?d[i]:ref;
                X+=len*ux;Y+=len*uy;dx+=len*du;dy+=len*dv;
            }
            const double p=ux+E*du,q=uy+E*dv,tt=p*p+q*q,w=sqrt(1.-E*tt);
            int t=start+2*(k*n+j);
            out[t]=dx/w;out[t+1]=(dy+l.F*si*(tt/(1.+w)))/w;
            work[t]=p/w;work[t+1]=q/w;
            if(f&&k==1&&j==0){cc[f-1]=out[t+1];dd[f-1]=work[t+1];}
            my+=out[t+1]*P[3*j+2]/3.;mv+=work[t+1]*P[3*j+2]/3.;
        }

