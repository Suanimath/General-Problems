// Requires XVec/xStep from o6disp.cuh, and isolate4sg on [0,1].
// Last element, penultimate vertex frame. d-line parallel input height 1.
// h in mm is last thickness. m is incident index for THIS skew ray;
// b is d-line glass index. Exit is always air.
struct O6Skew {
    XState z; double md,nd,f,a,c,r0,r1;
    __device__ bool set(XState ray,double b,double A,double C,double efl){
        z=ray;md=z.p.dot(z.p);nd=b;f=efl;a=A;c=C;
        double w=C+1./efl;
        if(!(fabs(w)>1.e-9&&fabs(z.x.x)>1.e-6&&md>1.&&nd>1.&&z.p.z>0.))return false;
        r0=(1.-nd)*A/w;r1=(1.-nd)*C/(nd*w);
        return isfinite(r0+r1);
    }
    // Evaluate the actual forward root. Retain the image point on
    // x=0 of this one ray; this is not a free refocus of the detector.
    __device__ bool exit(double t,double&Q,double&bfd,double&height,double&walk)const{
        double R=r0+r1*t;
        if(!(fabs(R)>1.e-5))return false;
        XState u=z;u.x.z-=t;
        XStep io;
        if(!xStep(u,1./R,1.,0.,io,true))return false;
        Q=u.p.x;
        if(fabs(Q)<1.e-9)return false;
        double d=-u.x.x/Q;
        bfd=u.x.z+d*u.p.z;
        height=u.x.y+d*u.p.y;
        walk=io.t;
        return isfinite(bfd+height)&&d>0.;
    }
    __device__ __noinline__ int roots(double aim,double lo,double hi,double*out,int&raw,int&checks)const{
        // v on [0,1], R=r0+r1*(lo+(hi-lo)*v). Z=X-(t+R)e_z.
        double step=hi-lo,r=r0+r1*lo,u=r1*step;
        double z0=z.x.z-lo,x=z.x.x,p=z.p.x,e=aim-p;
        double L[2]={z.x.x*p+z.x.y*z.p.y+(z0-r)*z.p.z,-(step+u)*z.p.z};
        double U[3]={x*x+z.x.y*z.x.y+z0*(z0-2.*r),-2.*(z0*(step+u)-r*step),step*(step+2.*u)};
        double k=((md-1.)*p*p+2.*e*md*p)/md;
        double V[2]={2.*((md-1.)*x*p+e*md*x+(e*p-k)*L[0]),2.*(e*p-k)*L[1]};
        double W[3]={(md-1.)*x*x+2.*e*x*L[0]+e*e*r*r-k*U[0],
                    2.*e*(x*L[1]+e*r*u)-k*U[1],e*e*u*u-k*U[2]};
        double F[5]={};
        for(int i=0;i<=2;i++){
            for(int j=0;j<=2;j++)F[i+j]+=md*W[i]*W[j];
            for(int j=0;j<2;j++)for(int l=0;l<2;l++)
                F[i+j+l]+=(U[i]*V[l]-2.*W[i]*L[l])*V[j];
        }
        double mag=0.,a[5];
        for(int i=0;i<=4;i++)mag=fmax(mag,fabs(F[i]));
        if(!(mag>1.e-28&&isfinite(mag)))return 0;
        for(int i=0;i<=4;i++)F[i]/=mag;
        int count=isolate4sg(F,a),n=0;raw+=count;
        for(int i=0;i<count;i++){
            double t=lo+step*a[i];
            double q=0.,h=0.,b=0.,s=0.;bool ok=false;
            for(int j=0;j<6;j++){
                ++checks;
                if(!exit(t,q,b,h,s))break;
                if(fabs(q-aim)<2.e-12){ok=true;break;}
                // Different cap and reverse-Snell roots are rejected.
                // Refine only a close physical root.
                if(fabs(q-aim)>1.e-6)break;
                double dt=2.e-6*(1.+fabs(t)),y,z1,z2,z3;
                ++checks;
                if(!exit(t+dt,y,z1,z2,z3)||fabs(y-q)<1.e-15)break;
                double change=(q-aim)*dt/(y-q);
                if(fabs(change)>.001*step)break;
                t-=change;
                if(t<lo||t>hi)break;
            }
            if(!ok||!(b>1.))continue;
            bool fresh=true;
            for(int j=0;j<n;j++)fresh&=fabs(t-out[4*j])>1.e-8*(1.+fabs(t));
            if(!fresh)continue;
            out[4*n]=t;out[4*n+1]=b;out[4*n+2]=h;out[4*n+3]=fabs(q-aim);
            n++;
        }
        return n;
    }
};
