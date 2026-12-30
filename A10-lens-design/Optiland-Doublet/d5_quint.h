// Concatenate after d5_quartic.h. Focal units are used throughout.
// One matrix fixes both input columns just before the rear element.
// Targets Z,U are the d-index linearised F-C axial and transverse
// coefficients, normalised by inverse rear Abbe. P is either f*Petzval
// or the last paraxial ray height. Simple regular roots are used as seeds.
struct Bridge5{
    double n,m,q,B,b,u,v,Z,U,P;
    D5 void parts(double*X,double*V,double*W)const{
        double r=v-1.,a=q/(n*v*v);
        X[0]=-r*r*a;
        X[1]=u*(q/v+2*r*a)-Z-B*(u+1.);
        X[2]=u*u*(q/v-a);
        // Symbolic cancellation across b*B*(u+1) makes R more stable.
        V[0]=-b*X[0];
        V[1]=B*r*a*v-b*u*(q/v+2*r*a)+b*Z-B*U;
        V[2]=B*u*(q-a*v)-b*X[2];
        for(int j=0;j<3;j++)W[j]=V[j]+X[j]/m;
    }
    D5 void polynomial(double *p,int mode)const{
        double X[3],V[3],W[3],D[5]={},L[5]={};
        parts(X,V,W);
        for(int i=0;i<6;i++)p[i]=0.;
        for(int i=0;i<3;i++){
            D[i+1]+=B*W[i];
            L[i+1]+=(u+1.)*B*W[i];
            for(int j=0;j<3;j++){
                D[i+j]+=V[i]*X[j];
                L[i+j]+=(u*V[i]-X[i])*X[j];
            }
        }
        if(mode==1){
            for(int i=0;i<5;i++)p[i]=D[i];
            for(int i=0;i<3;i++)p[i+1]-=P*W[i];
            return;
        }
        double a=-m*B*(v-1.)*(v-1.)/(n*v),b0=-m*B*(u/(n*v)+P);
        for(int i=0;i<5;i++){
            p[i]+=a*D[i];
            p[i+1]+=b0*D[i]+L[i];
        }
    }
    D5 bool recover(double h,int mode,double* out)const{
        const double r=v-1.,x=(u-r/h)/v,H=(1.+h*u)/v,g=(b-h)/v;
        double X[3],V[3],W[3];parts(X,V,W);
        double T=d5val<2>(X,h),R=d5val<2>(V,h),L=d5val<2>(W,h);
        if(!(fabs(R)>1.e-15&&fabs(L)>1.e-15))return false;
        double z=T/R,k=R*R/(h*L),A=B+z*k,db=(1.+b*z)/B;
        if(!(fabs(A)>1.e-9 && fabs(k)+fabs(z)<1.e6))return false;
        double q1=-x,q2=-r/h,q3=(u-z)/B,q4=(z+1.)/A;
        double P0=mode==1?A:(q1+q2)/n+(q3+q4)/m;
        double Z0=q*(u*H-h*x*x/n)-B*(u+1.)-k*z*(1.+z/m);
        double U0=q*h*(u-x/n)-b*(u+1.)-k*db*(1.+z/m);
        double er=fabs(P0-P)+fabs(Z-Z0)+fabs(U-U0);
        out[0]=h;out[1]=g;out[2]=k;out[3]=z;out[4]=A;
        out[5]=q1/(n-1.);out[6]=q2/(1.-n);out[7]=q3/(m-1.);out[8]=q4/(1.-m);out[9]=er;
        return er<1.e-7;
    }
    D5 int calculate(int mode,double lim,double *out)const{
        if(!(fabs(v)>1.e-9&&fabs(B)>1.e-9))return 0;
        double p[6],r[5];
        polynomial(p,mode);
        int nr=0;
        if(mode==1)nr=d5roots(p,lim,r);
        else{
            double u0[5],critical[4];
            for(int j=0;j<5;j++)u0[j]=(j+1)*p[j+1];
            int nc=d5roots(u0,lim,critical);
            nr=d5isolate<5>(p,critical,nc,lim,r);
        }
        int k=0;
        for(int j=0;j<nr;j++)if(r[j]>0. && recover(r[j],mode,out+10*k))k++;
        return k;
    }
};
D5 int bridge_one(const double *x,int mode,double lim,double *out){
    Bridge5 a={x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9]};
    return a.calculate(mode,lim,out);
}
#ifdef __CUDACC__
extern "C" __global__ void bridge_many(const double *x,int n,int mode,double lim,double*y,int*count){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n)count[j]=bridge_one(x+10*j,mode,lim,y+50*j);
}
#else
extern "C" void bridge_many(const double *x,int n,int mode,double lim,double*y,int*count){
    for(int j=0;j<n;j++)count[j]=bridge_one(x+10*j,mode,lim,y+50*j);
}
#endif
