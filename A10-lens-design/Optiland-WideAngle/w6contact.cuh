// Mixed forward-mode differentiation of each active W6 contact. Fine
// profile, 8 elements E3/4 joined. Mixed terms are derivatives, not half.
// Absorption does not change any path in the nominal real-index optics.
struct WC {
    double v,a,b,ab;
    DEV WC(double q=0.,double x=0.,double y=0.,double xy=0.):v(q),a(x),b(y),ab(xy){}
};
DEV WC operator+(WC u,WC v){return WC(u.v+v.v,u.a+v.a,u.b+v.b,u.ab+v.ab);}
DEV WC operator-(WC u,WC v){return WC(u.v-v.v,u.a-v.a,u.b-v.b,u.ab-v.ab);}
DEV WC operator-(WC u){return WC(-u.v,-u.a,-u.b,-u.ab);}
DEV WC operator*(WC u,WC v){
    return WC(u.v*v.v,u.a*v.v+u.v*v.a,u.b*v.v+u.v*v.b,
              u.ab*v.v+u.v*v.ab+u.a*v.b+u.b*v.a);
}
DEV WC operator/(WC u,WC v){
    double s=u.v/v.v,x=(u.a-s*v.a)/v.v,y=(u.b-s*v.b)/v.v;
    return WC(s,x,y,(u.ab-s*v.ab-x*v.b-y*v.a)/v.v);
}
DEV WC wcRoot(WC q){
    double a=sqrt(q.v),x=q.a/(2*a),y=q.b/(2*a);
    return WC(a,x,y,(q.ab-2*x*y)/(2*a));
}
DEV WC wcSag(WC c,WC r){WC t=c*r;return t*r/(1.+wcRoot(1.-t*t));}
DEV WC wcMin(WC u,WC v){return u.v<v.v?u:v;}
DEV WC wcMax(WC u,WC v){return u.v>v.v?u:v;}
DEV WC wcInc(int slot,int i,int j){return WC(0.,double(slot==i),double(slot==j),0.);}
struct WCLens{WC c[16],t[16],n[24],rad;};
struct WCPath{double u,v,deg,w;};
struct WCAim{double x,y,xx,xy,yx,yy;};
constexpr int WCN=16+ND;
static_assert(sizeof(WCLens)==57*32,"lens stride");
static_assert(sizeof(WCAim)==6*8&&sizeof(WCPath)==4*8,"path stride");
// Relative to the archived n. The d-line power preserving scale is
// exactly affine in the first glass variable even when n is nonlinear.
KERNEL void wcChart(const Lens*src,WCLens*rows){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>WMD)return;
    int i=-1,j=-1;if(b<WMD)wmIndex(b,i,j);
    const Lens&L=*src; WCLens&z=rows[b];
    int ic=0,it=14;
    #pragma unroll 1
    for(int k=0;k<8;k++){
        int l=NZ+6*k;
        double n=L.n[3*k+1];
        WC ratio=1.+wcInc(l,i,j)*((n-1.)/5.);
        WC v=wcInc(l+1,i,j)/50.,w=wcInc(l+2,i,j)/1350.;
        z.n[3*k]=1.+((L.n[3*k]-1.)+(n-1.)*(w+.7*v))/ratio;
        z.n[3*k+1]=1.+(n-1.)/ratio;
        z.n[3*k+2]=1.+((L.n[3*k+2]-1.)+(n-1.)*(w-.3*v))/ratio;
        for(int r=2*k;r<=2*k+1;r++){
           if(r==6)z.c[r]=z.c[5];
           else if(r!=15)z.c[r]=.01*(100.*(L.a[r]*ratio)+wcInc(ic++,i,j));
           if(r==5)z.t[r]=0.;
           else z.t[r]=L.a[16+r]*((r&1)?WC(1.):z.n[3*k+1]/n)+wcInc(it++,i,j);
        }
    }
    WC A=1.,C=0.,n=1.;
    #pragma unroll 1
    for(int p=0;p<16;p++)if(p!=5){
        if(p==6)z.rad=A*ef/(2.*fn);
        if(p==15)z.c[p]=(C+1./ef)/((1.-n)*A);
        WC next=(p&1)?WC(1.):z.n[3*(p>>1)+1];
        C=C-(next-n)*z.c[p]*A;
        A=A+(z.t[p]/next)*C;
        n=next;
    }
}
DEV WCPath wcDir(int p,int na,int fields){
    int s=p%(na+2),j=p/(na+2);
    double v=0.,u=0.;
    if(s==1)v=1.;
    else if(s==na+1)v=-1.;
    else if(s>1)sincos(PI*double(s-1)/na,&u,&v);
    return {u,v,30.*(j/3)/(fields-1),double(j%3)};
}
KERNEL void wcFoot(const Lens*src,int start,int len,int na,int fields,double*height,int*bad){
    int k=blockDim.x*blockIdx.x+threadIdx.x;if(k>=len)return;
    int p=start+k;WCPath ray=wcDir(p,na,fields);
    Hit h={};double step=1.e3;int reps=0;
    if(!shoot(*src,int(ray.w),ray.deg,ray.u,ray.v,h,height+16*p,step,reps))atomicAdd(bad,1);
}
KERNEL void wcChoose(int len,int na,int fields,const double*height,WCPath*path,double*rec){
    int j=blockIdx.x;
    if(j>=16){path[j]=WCPath{0.,0.,fdeg(j-16),1.};return;}
    // Include both meridional edges and only one member of every
    // rotationally reflected pair. Equal radii at the stop share derivatives.
    double peak=-1.,other=-1.;int id=0,alt=0;
    for(int i=0;i<len;i++){
        double a=height[16*i+j];
        if(a>peak){alt=id;other=peak;peak=a;id=i;}
        else if(a>other){alt=i;other=a;}
    }
    WCPath d=wcDir(id,na,fields),e=wcDir(alt,na,fields);
    path[j]=d;
    double*q=rec+10*j;
    q[0]=sqrt(peak);q[1]=d.u;q[2]=d.v;q[3]=d.deg;q[4]=d.w;
    q[5]=sqrt(peak)-sqrt(other);q[6]=e.u;q[7]=e.v;q[8]=e.deg;q[9]=e.w;
}
// March to the requested physical cap, or use 16 for the common sensor.
__device__ __noinline__ bool wcTrace(const WCLens&L,int wave,double deg,WC x,WC y,
                              int target,WC&X,WC&Y){
    double sn,cs;sincos(PI/180.*deg,&sn,&cs);
    WC z=0.,u=0.,v=sn,w=cs,n=1.;
    #pragma unroll 1
    for(int p=0;p<16;p++)if(p!=5){
        WC c=L.c[p],m=(p&1)?WC(1.):L.n[3*(p>>1)+wave];
        WC a=z-.5*c*(x*x+y*y+z*z),b=w-c*(u*x+v*y+w*z);
        WC r=wcRoot(b*b+2.*c*a);
        WC t=b.v>0.?(-2.*a)/(b+r):(b-r)/c;
        x=x+t*u;y=y+t*v;z=z+t*w;
        if(!(r.v>0.&&1.-c.v*z.v>0.&&(p==0||t.v>=0.)))return false;
        if(p==target){X=x;Y=y;return true;}
        WC nx=-c*x,ny=-c*y,nz=1.-c*z;
        WC ca=nx*u+ny*v+nz*w,e=n/m,ct=wcRoot(1.-e*e*(1.-ca*ca)),g=ct-e*ca;
        u=e*u+g*nx;v=e*v+g*ny;w=e*w+g*nz;
        if(!(ca.v>0.&&ct.v>0.&&w.v>0.))return false;
        z=z-L.t[p];n=m;
    }
    WC l=-z/w;X=x+l*u;Y=y+l*v;
    return l.v>0.&&isfinite(Y.v);
}

// Solve the nonlinear aim once, with two first derivatives at that root.
KERNEL void wcAim(const Lens*src,const WCLens*rows,const WCPath*path,WCAim*roots,int*bad){
    int k=threadIdx.x+blockIdx.x*blockDim.x;if(k>=WCN)return;
    const WCLens&L=rows[WMD];WCPath a=path[k];
    double dx=a.u*L.rad.v,dy=a.v*L.rad.v;
    double x=dx/src->a[35],y=(dy-src->a[36]*tan(PI/180.*a.deg))/src->a[35];
    WC X,Y;
    for(int n=0;n<16;n++){
        if(!wcTrace(L,int(a.w),a.deg,WC(x,1.),WC(y,0.,1.),6,X,Y))break;
        double det=X.a*Y.b-X.b*Y.a;
        if(!(fabs(det)>1.e-12))break;
        double ex=dx-X.v,ey=dy-Y.v;
        if(fabs(ex)+fabs(ey)<1.e-13){
            roots[k]=WCAim{x,y,Y.b/det,-X.b/det,-Y.a/det,X.a/det};return;
        }
        x+=(Y.b*ex-X.b*ey)/det;y+=(X.a*ey-Y.a*ex)/det;
    }
    atomicAdd(bad,1);
}
// At the exact root the differential w.r.t. initial ray position of a
// Newton sweep with frozen inverse is zero. Two corrections therefore
// recover all first AND mixed derivatives. The third trace verifies them.
KERNEL void wcSolve(const WCLens*rows,const WCPath*path,const WCAim*roots,int start,
                  int len,WC*out,double*test,int*bad){
    int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=len*WCN)return;
    int b=t/WCN+start,k=t%WCN;
    const WCLens&L=rows[b];WCAim r=roots[k];WCPath p=path[k];
    WC x=r.x,y=r.y,X,Y;
    for(int iter=0;iter<3;iter++){
        if(!wcTrace(L,int(p.w),p.deg,x,y,6,X,Y)){atomicAdd(bad+1,1);return;}
        WC ex=L.rad*p.u-X,ey=L.rad*p.v-Y;
        if(iter==2){
            double*q=test+3*(b*WCN+k);
            q[0]=fabs(ex.v)+fabs(ey.v);
            q[1]=fabs(ex.a)+fabs(ex.b)+fabs(ey.a)+fabs(ey.b);
            q[2]=fabs(ex.ab)+fabs(ey.ab);
        }else{
            x=x+r.xx*ex+r.xy*ey;y=y+r.yx*ex+r.yy*ey;
        }
    }
    int target=k==5?6:k<16?k:16;
    if(target!=6&&!wcTrace(L,int(p.w),p.deg,x,y,target,X,Y)){atomicAdd(bad+2,1);return;}
    WC q=k<16?wcRoot(X*X+Y*Y):Y/(ef*tan(PI/180.*p.deg))-1.;
    if(!isfinite(q.v+q.a+q.b+q.ab)){atomicAdd(bad+3,1);return;}
    out[b*WCN+k]=q;
}
// Keep every row of the Hessian separately, so multipliers can be
// refreshed without retracing. Hessians are symmetric by construction.
DEV void wcRow(WC x,int k,int entry,int i,int j,double*slack,double*A,double*H,int*bad){
    if(!isfinite(x.v+x.a+x.b+x.ab))atomicAdd(bad+4,1);
    if(!entry)slack[k]=x.v;
    if(i==j)A[k*WPN+i]=x.a;
    H[(k*WPN+i)*WPN+j]=x.ab;
    H[(k*WPN+j)*WPN+i]=x.ab;
}
KERNEL void wcMechanics(const WCLens*L,const WC*rays,double*slack,double*A,double*H,int*bad){
    int entry=blockIdx.x*blockDim.x+threadIdx.x;if(entry>=WMD)return;
    int i,j;wmIndex(entry,i,j);
    const WCLens&z=L[entry];const WC*height=rays+entry*WCN;WC h[16],R[16];
    #pragma unroll 1
    for(int p=0;p<16;p++)h[p]=height[p]*1.000001+.000012;
    #pragma unroll 1
    for(int p=0;p<16;p+=2)R[p]=R[p+1]=wcMax(h[p],h[p+1]);
    R[4]=R[5]=R[6]=R[7]=wcMax(R[4],R[7]);
    int k=0;
    #define WCS(vv) wcRow((vv),k++,entry,i,j,slack,A,H,bad)
    #pragma unroll 1
    for(int p=0;p<16;p++)if(p!=6){
        if(p==5){
            WCS(.999990-z.c[p]*h[4]);WCS(.999990-z.c[p]*h[5]);WCS(.999990-z.c[p]*h[7]);
        }else{WCS(.999990-z.c[p]*R[p]);WCS(.999990+z.c[p]*R[p]);}
    }
    WC ttl=0.;
    #pragma unroll 1
    for(int p=0;p<16;p++){
        ttl=ttl+z.t[p];
        if(p==5||p==15)continue;
        WC r=wcMin(R[p],R[p+1]);
        WCS(z.t[p]-(p%2?.0003:2.000005));
        WCS(z.t[p]+wcSag(z.c[p+1],r)-wcSag(z.c[p],r)-(p%2?.0003:1.000005));
    }
    WCS(z.t[15]-12.000005);WCS(79.99999-ttl);
    #pragma unroll 1
    for(int p=16;p<WCN;p++){WCS((.0199999-height[p])*15.);WCS((.0199999+height[p])*15.);}
    #undef WCS
    if(k!=NC)atomicAdd(bad+5,1);
}
