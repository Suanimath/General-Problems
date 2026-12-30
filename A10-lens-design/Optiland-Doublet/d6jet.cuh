// Rotational order three in pupil p and transverse incident momentum s.
// v=p*(a+r|p|²+c p.s+d |s|²)+s*(b+e|p|²+h p.s+k|s|²).
// A linear motion of the entrance pupil multiplies every cubic orbit.
#define J6 __device__ __forceinline__
struct J6Vec {
    double a,b,r,c,d,e,h,k;
    J6 J6Vec mul(double q)const{return {a*q,b*q,r*q,c*q,d*q,e*q,h*q,k*q};}
    J6 J6Vec add(J6Vec v)const{return {a+v.a,b+v.b,r+v.r,c+v.c,d+v.d,e+v.e,h+v.h,k+v.k};}
    J6 J6Vec tilt(double scale,J6Vec u)const{
        // scale * leading part of *this * |leading part of u|^2
        double x=scale*u.a*u.a,y=2.*scale*u.a*u.b,z=scale*u.b*u.b;
        return {0.,0.,a*x,a*y,a*z,b*x,b*y,b*z};
    }
    J6 void repair(const J6Vec&u,double pupil){
        // The target is eps * pupil. The third-degree hit of the
        // uncontrolled ray on the actual stop must be subtracted.
        double w=a/pupil;r-=w*u.r;c-=w*u.c;d-=w*u.d;
        e-=w*u.e;h-=w*u.h;k-=w*u.k;
    }
    J6 void at(double x,double y,double s,double&ox,double&oy)const{
        double w=x*x+y*y,q=a+r*w+c*y*s+d*s*s;
        ox=x*q;oy=y*q+s*(b+e*w+h*y*s+k*s*s);
    }
    J6 void orthogonal(double s,double*out)const{
        // Exact orthogonal second moment over a uniform stop-area disk.
        double w=s*s,t=a+d*w+2.*r/3.;
        out[0]=.5*t;out[1]=.5*(t+h*w);out[2]=r/6.;
        out[3]=.28867513459481288225*s*c;
        out[4]=.28867513459481288225*s*(e+.5*c);
        out[5]=s*(b+w*k+.5*e+.25*c);
    }
};
struct J6Map{
    J6Vec image,slope,cap[4],aim;
    __device__ __noinline__ bool set(const Path&l,int w,double sensor){
        J6Vec y={l.stop/l.a[w],-l.b[w]/l.a[w]},p={0.,1.};
        aim={};
        for(int j=0;j<4;j++){
            double n=l.N[w][j],m=l.N[w][j+1],c=l.c[j];
            J6Vec v=y.add(p.tilt(.5*c/n,y));
            cap[j]=v;
            if(l.slot==j)aim=v;
            J6Vec inc=p.add(y.mul(n*c));
            p=p.add(v.mul(-c*(m-n))).add(y.tilt(-.5*c*(1./n-1./m),inc));
            J6Vec out=p.mul(1./m);
            slope=out.add(out.tilt(.5,out));
            y=v.add(out.tilt(-.5*c,y));
            if(j==1&&l.slot==4)aim=y.add(slope.mul(l.frac*l.d[1]));
            if(j==3&&l.slot==11)aim=y;
            y=y.add(slope.mul(j==3?sensor:l.d[j]));
        }
        image=y;
        image.repair(aim,l.stop);slope.repair(aim,l.stop);
        for(int j=0;j<4;j++)cap[j].repair(aim,l.stop);
        return isfinite(image.r+image.h+image.a+slope.b+image.k);
    }
};
// Gauge check independent of the cubic recurrences. Use the real Newton
// aim and the forward spherical map. Report the fifth-order slope in eps.
__device__ __noinline__ bool j6real(const Path&l,int w,double x,double y,double si,double sensor,
                        double&X,double&Y,double&U,double&V){
    double co=sqrt(1.-si*si),a,b,err;
    if(!l.aim(w,x*l.stop,y*l.stop,si,co,a,b,err))return false;
    Ray q={a,b,0.,si,co};
    for(int j=0;j<4;j++){
        Ray o;Cap p;
        if(!hit(q,l.c[j],p)||!refract(q,l.N[w][j]/l.N[w][j+1],p,o))return false;
        double d=((j==3?sensor:l.d[j])-p.z)/o.n;
        o.x=p.x+d*o.l;o.y=p.y+d*o.m;q=o;
    }
    X=q.x;Y=q.y;U=q.l/q.n;V=q.m/q.n;
    return true;
}
extern "C" __global__ void j6control(int B,const double*Z,const double*G,const int*slot,
                double*err,int*fail){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    Path l;
    if(!l.init(Z+9*b,G+6*b,slot[b])){atomicAdd(fail,1);return;}
    double f=l.A*l.F+.1*Z[9*b+6],*y=err+b*12;
    for(int w=0;w<3;w++){
        J6Map v;
        if(!v.set(l,w,f)){atomicAdd(fail,1);return;}
        for(int field=0;field<3;field++){
            double s=sin(.02617993877991494365*field),q[6],u[6];
            v.image.orthogonal(s,q);v.slope.orthogonal(s,u);
            double xx=0.,xp=0.,pp=0.,Xbar=0.,Pbar=0.;
            for(int k=0;k<2;k++){
                double r=sqrt(.5+(k?.28867513459481288225:-.28867513459481288225));
                for(int j=0;j<8;j++){
                    double a=6.283185307179586*j/8.,x=r*cos(a),z=r*sin(a);
                    double X,Y,U,V;
                    v.image.at(x,z,s,X,Y);v.slope.at(x,z,s,U,V);
                    Xbar+=Y/16.;Pbar+=V/16.;
                    Y-=q[5];V-=u[5];xx+=(X*X+Y*Y)/16.;
                    xp+=(X*U+Y*V)/16.;pp+=(U*U+V*V)/16.;
                    for(int t=0;t<5;t++){
                        double e=ldexp(1.,-t);
                        v.image.at(e*x,e*z,e*s,X,Y);v.slope.at(e*x,e*z,e*s,U,V);
                        double A,B1,C,D;
                        if(!j6real(l,w,e*x,e*z,e*s,f,A,B1,C,D)){atomicAdd(fail,1);return;}
                        y[t]=fmax(y[t],hypot(X-A,Y-B1));
                        y[5+t]=fmax(y[5+t],hypot(U-C,V-D));
                    }
                }
            }
            for(int i=0;i<5;i++){
                xx-=q[i]*q[i];xp-=q[i]*u[i];pp-=u[i]*u[i];
            }
            y[10]=fmax(y[10],fmax(fabs(xx),fmax(fabs(xp),fabs(pp))));
            y[11]=fmax(y[11],fmax(fabs(Xbar-q[5]),fabs(Pbar-u[5])));
        }
    }
    if(!(y[10]<1.e-12&&y[11]<1.e-12&&y[4]<1.e-6&&y[9]<1.e-6))atomicAdd(fail,1);
}
__device__ __noinline__ int jetTrace(const double*z,const double*G,const double*P,int n,
        int slot,double e,double amin,double*out,double*info,double*work,bool fixed=false){
    Path l;if(n!=3||!l.init(z,G,slot))return -1;
    const int m=54;
    const double ref=l.F*l.A;
    auto c=l.c;auto d=l.d;
    double r[4]={},cl=1.,walk=10.,miss=0.;
    double cc[2],dd[2],tan[2],ab=0.,bb=0.;
    for(int w=0;w<3;w++){
       J6Map zt;if(!zt.set(l,w,ref))return -2;
       for(int f=0;f<3;f++){
          double ang=.02617993877991494365*f,s=sin(ang),x,y;
          int j=(f*3+w)*6;
          zt.image.orthogonal(s,out+j);zt.slope.orthogonal(s,work+j);
          if(f&&w==1){
             zt.image.at(0.,0.,s,x,cc[f-1]);zt.slope.at(0.,0.,s,x,dd[f-1]);
             tan[f-1]=s/cos(ang);
          }
          for(int k=0;k<4;k++){
             for(int t=-1;t<=1;t++){
                 zt.cap[k].at(t?0.:1.,double(t),s,x,y);r[k]=fmax(r[k],x*x+y*y);
             }
          }
       }
    }
    for(int f=0;f<3;f++){
        int p=f*18;
        double my=(out[p+5]+out[p+11]+out[p+17])/3.;
        double mv=(work[p+5]+work[p+11]+work[p+17])/3.;
        for(int i=0;i<18;i++){
           int t=p+i;
           out[t]=(out[t]-(i%6==5?my:0.))/.060;
           work[t]=(work[t]-(i%6==5?mv:0.))/.060;
           ab+=out[t]*work[t];bb+=work[t]*work[t];
        }
    }
    // Rest of geometry, sign and sensor checks come from the real solver.

