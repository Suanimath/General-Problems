// Fifth-degree thick singlets with a prescribed common stop.
struct J5Map {
   O6V image,slope,cap[4],aim;
   __device__ __noinline__ bool set(const Path&l,int w,double sensor){
       O6Jet j;j.start(l.stop,l.a[w],l.b[w]);aim={};
       #pragma unroll 1
       for(int i=0;i<4;i++){
           cap[i]=j.refract(l.c[i],l.N[w][i],l.N[w][i+1],slope);
           if(i==l.slot)aim=cap[i];
           if(i==1&&l.slot==4)aim=j.y+slope*(l.frac*l.d[1]);
           if(i==3&&l.slot==11)aim=j.y;
           j.y=j.y+slope*(i==3?sensor:l.d[i]);
       }
       image=j.y.repair(aim,l.stop);
       slope=slope.repair(aim,l.stop);
       #pragma unroll 1
       for(int i=0;i<4;i++)cap[i]=cap[i].repair(aim,l.stop);
       return isfinite(image.p.r+image.s.hh+image.p.rq+slope.p.h+image.p.hq);
   }
};
// Check the cubic part separately, and verify radial moments against a
// degree-5 Gauss rule in r^2 and 12 angles. No extra evaluation in training.
extern "C" __global__ void j5control(int B,const double*Z,const double*G,const int*slot,
                  double*err,int*fail){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    Path l;
    if(!l.init(Z+9*b,G+6*b,slot[b])){atomicAdd(fail,1);return;}
    double f=l.A*l.F+.1*Z[9*b+6],*y=err+b*15;
    for(int w=0;w<3;w++){
        J5Map v;J6Map a3;
        if(!v.set(l,w,f)||!a3.set(l,w,f)){atomicAdd(fail,1);return;}
        for(int field=0;field<3;field++){
            double s=sin(.02617993877991494365*field),q[12],u[12];
            v.image.modes(s,q);v.slope.modes(s,u);
            double xx=0.,xp=0.,pp=0.,Xbar=0.,Pbar=0.;
            #pragma unroll 1
            for(int k=0;k<3;k++){
                double r=sqrt(.5+(k-1)*.38729833462074168852),wt=(k==1?4./9.:5./18.)/12.;
                #pragma unroll 1
                for(int j=0;j<12;j++){
                    double a=6.283185307179586*j/12.,x=r*cos(a),z=r*sin(a);
                    double X,Y,U,V,L,M;
                    v.image.at(x,z,s,X,Y);v.slope.at(x,z,s,U,V);
                    Xbar+=Y*wt;Pbar+=V*wt;
                    Y-=q[0];V-=u[0];xx+=(X*X+Y*Y)*wt;
                    xp+=(X*U+Y*V)*wt;pp+=(U*U+V*V)*wt;
                    v.image.third().at(x,z,s,X,Y);v.slope.third().at(x,z,s,U,V);
                    a3.image.at(x,z,s,L,M);y[12]=fmax(y[12],hypot(X-L,Y-M));
                    a3.slope.at(x,z,s,L,M);y[13]=fmax(y[13],hypot(U-L,V-M));
                    for(int t=0;t<5;t++){
                        double e=ldexp(1.,-t);
                        v.image.at(e*x,e*z,e*s,X,Y);v.slope.at(e*x,e*z,e*s,U,V);
                        double A,B1,C,D;
                        if(!j6real(l,w,e*x,e*z,e*s,f,A,B1,C,D)){atomicAdd(fail,1);return;}
                        y[t]=fmax(y[t],hypot(X-A,Y-B1));
                        y[5+t]=fmax(y[5+t],hypot(U-C,V-D));
                        if(!t){
                           a3.image.at(x,z,s,L,M);
                           y[14]=fmax(y[14],hypot(A-L,B1-M));
                        }
                    }
                }
            }
            for(int i=1;i<12;i++){
                xx-=q[i]*q[i];xp-=q[i]*u[i];pp-=u[i]*u[i];
            }
            y[10]=fmax(y[10],fmax(fabs(xx),fmax(fabs(xp),fabs(pp))));
            y[11]=fmax(y[11],fmax(fabs(Xbar-q[0]),fabs(Pbar-u[0])));
        }
    }
    if(!(y[10]<1.e-12&&y[11]<1.e-12&&y[12]<1.e-12&&y[13]<1.e-12&&
         y[4]<1.e-7&&y[9]<1.e-7))atomicAdd(fail,1);
}
__device__ __noinline__ int jetTrace(const double*z,const double*G,const double*P,int n,
        int slot,double e,double amin,double*out,double*info,double*work,bool fixed=false){
    Path l;if(n!=6||!l.init(z,G,slot))return -1;
    const int m=108;
    const double ref=l.F*l.A;
    auto c=l.c;auto d=l.d;
    double r[4]={},cl=1.,walk=10.,miss=0.;
    double cc[2],dd[2],tan[2],ab=0.,bb=0.;
    #pragma unroll 1
    for(int w=0;w<3;w++){
       J5Map zt;if(!zt.set(l,w,ref))return -2;
       for(int f=0;f<3;f++){
          double ang=.02617993877991494365*f,s=sin(ang),x,y;
          int j=(f*3+w)*12;
          zt.image.modes(s,out+j);zt.slope.modes(s,work+j);
          if(f&&w==1){
             zt.image.at(0.,0.,s,x,cc[f-1]);zt.slope.at(0.,0.,s,x,dd[f-1]);
             tan[f-1]=s/cos(ang);
          }
          for(int k=0;k<4;k++)for(int t=-1;t<=1;t++){
              zt.cap[k].at(t?0.:1.,double(t),s,x,y);r[k]=fmax(r[k],x*x+y*y);
          }
       }
    }
    for(int f=0;f<3;f++){
        int p=f*36;
        double my=(out[p]+out[p+12]+out[p+24])/3.;
        double mv=(work[p]+work[p+12]+work[p+24])/3.;
        for(int i=0;i<36;i++){
           int t=p+i;
           out[t]=(out[t]-(i%12==0?my:0.))/.060;
           work[t]=(work[t]-(i%12==0?mv:0.))/.060;
           ab+=out[t]*work[t];bb+=work[t]*work[t];
        }
    }
