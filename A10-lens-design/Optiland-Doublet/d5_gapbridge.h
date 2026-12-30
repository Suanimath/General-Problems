// This chart parameterises the exact same matrix by the variable g
// (physical gap / focal length). No division by the lower right entry.
// modes 0/1 solve P or A; 2/3 use supplied g via P with regular and
// last-aplanatic branches, respectively.
struct GapBridge5{
    double n,m,q,B,b,u,v,Z,U,P;
    D5 void polynomial(double* dst,int mode)const{
        double X[3]={},R[3]={},W[3],D[5]={},L[5]={};
        const double H[2]={B,-u},h[2]={b,-v},d[2]={B-1.,-u};
        for(int j=0;j<6;j++)dst[j]=0.;
        for(int j=0;j<2;j++){
            X[j]-=(Z+B*(u+1.))*h[j];
            R[j]+=(b*Z-B*U)*h[j]-q*b*d[j]/n;
            R[j+1]+=q*(d[j]/n-u*h[j]);
            for(int k=0;k<2;k++)X[j+k]+=q*(u*H[j]*h[k]-d[j]*d[k]/n);
        }
        for(int j=0;j<3;j++){
            W[j]=R[j]+X[j]/m;
            for(int k=0;k<2;k++){
                D[j+k]+=B*h[k]*W[j];
                L[j+k]+=B*h[k]*W[j]*(u+1.);
                if(mode==1)dst[j+k]-=P*h[k]*W[j];
            }
            for(int k=0;k<3;k++){
                D[j+k]+=X[j]*R[k];
                L[j+k]+=(u*R[j]-X[j])*X[k];
            }
        }
        for(int j=0;j<5;j++){
            if(mode==1)dst[j]+=D[j];
            else for(int k=0;k<2;k++){
                double F=((k==0?2.-v:0.)-H[k])/n-P*h[k];
                dst[j+k]+=m*B*F*D[j]+h[k]*L[j];
            }
        }
    }
    D5 bool recover(double g,int mode,double* out)const{
        const double H=B-g*u,h=b-g*v;
        if(!(h>1.e-9))return false;
        const double x=(H-1.)/h;
        const double X=q*(u*H-h*x*x/n)-Z-B*(u+1.);
        const double R=q*(-g*u+x*(g-b)/n)+b*Z-B*U;
        double z,k;
        if(mode==3){
            z=-m;k=(P-B)/z;
        }else if(fabs(X)+fabs(R)<1.e-12){
            // A positive k requires z=-m. Direct recovery is regular
            // except when the requested rear height is infinite.
            z=-m;
            double A=mode==1?P:(1.-m)/(m*(P-(2.-H-v)/(n*h))-(u+m)/B);
            k=(A-B)/z;
        }else{
            if(!(fabs(R)>1.e-14&&fabs(R+X/m)>1.e-14))return false;
            z=X/R;
            k=R*R/(R+X/m);
        }
        double A=B+z*k,db=(1.+b*z)/B;
        if(!(fabs(A)>1.e-9 && fabs(k)+fabs(z)<1.e6))return false;
        double q1=-x,q2=(1.-v)/h,q3=(u-z)/B,q4=(z+1.)/A;
        double P0=mode==1?A:(q1+q2)/n+(q3+q4)/m;
        double Z0=q*(u*H-h*x*x/n)-B*(u+1.)-k*z*(1.+z/m);
        double U0=q*h*(u-x/n)-b*(u+1.)-k*db*(1.+z/m);
        double er=mode<2?fabs(P0-P)+fabs(Z-Z0)+fabs(U-U0):fabs(Z-Z0)+fabs(U-U0);
        out[0]=h;out[1]=g;out[2]=k;out[3]=z;out[4]=A;
        out[5]=q1/(n-1.);out[6]=q2/(1.-n);out[7]=q3/(m-1.);out[8]=q4/(1.-m);out[9]=er;
        return er<1.e-7;
    }
    D5 int calculate(int mode,double lim,double *out)const{
        if(!(fabs(B)>1.e-9))return 0;
        if(mode==2)return recover(P,mode,out)?1:0;
        if(mode==3)return recover(lim,mode,out)?1:0;
        double p[6],r[5];polynomial(p,mode);
        int nr=0;
        if(mode==1)nr=d5roots(p,lim,r);
        else{
            double der[5],crit[4];
            for(int j=0;j<5;j++)der[j]=(j+1)*p[j+1];
            int nc=d5roots(der,lim,crit);
            nr=d5isolate<5>(p,crit,nc,lim,r);
        }
        int k=0;
        for(int j=0;j<nr;j++){
            if(r[j]<-1.e-9)continue;
            double g=fmax(0.,r[j]);
            if(recover(g,mode,out+10*k))k++;
        }
        return k;
    }
};
D5 int gap_bridge_one(const double*x,int mode,double lim,double*out){
    GapBridge5 a={x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9]};
    return a.calculate(mode,lim,out);
}
#ifdef __CUDACC__
extern "C" __global__ void gap_bridge_many(const double *x,int n,int mode,double lim,double*y,int*count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n)count[j]=gap_bridge_one(x+10*j,mode,lim,y+50*j);
}
#else
extern "C" void gap_bridge_many(const double*x,int n,int mode,double lim,double*y,int*count){
    for(int j=0;j<n;j++)count[j]=gap_bridge_one(x+10*j,mode,lim,y+50*j);
}
#endif
