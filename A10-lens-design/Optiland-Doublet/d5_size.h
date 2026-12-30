// Invert two true spectral combinations for a prescribed shape.
struct Size5{
    double B,Z,fc[2][3],ic[2][3];
    D5 void at(double R,double H,double la,double G,double n,double m,double N,double M,
               double O,double I,int k){
        const double a=1.+G*(N-1.),s=N-1.-(M-1.)*la*a;
        const double b=G+a*H/N,v=1.-(M-1.)*la*G+s*H/N;
        const double y=a-b*(N-1.)*R,z=s-v*(N-1.)*R;
        if(k<0){B=y;Z=z;return;}
        const double dm=(M-m)/(m-1.),q=(M-1.)/(m-1.);
        fc[k][0]=-dm*y-O;fc[k][1]=B*z-q*Z*y;fc[k][2]=-dm*z/M;
        ic[k][0]=-dm*b;ic[k][1]=B*v-q*Z*b-I;ic[k][2]=-dm*v/M;
    }
    D5 void eval(const double*x,const double*p,double*y){
        const double R=x[6],H=x[7],la=x[8],G=x[9],n=x[1],m=x[4];
        at(R,H,la,G,n,m,n,m,0.,1.,-1);
        at(R,H,la,G,n,m,x[0],x[3],p[0],p[1],0);
        at(R,H,la,G,n,m,x[2],x[5],p[2],p[3],1);
        double a[3]={},b[3]={};
        for(int j=0;j<3;j++){
            a[j]=p[4]*fc[0][j]+p[5]*fc[1][j]+p[6]*ic[0][j]+p[7]*ic[1][j];
            b[j]=p[8]*fc[0][j]+p[9]*fc[1][j]+p[10]*ic[0][j]+p[11]*ic[1][j];
        }
        const double d=a[1]*b[2]-a[2]*b[1];
        const double C=(a[2]*b[0]-a[0]*b[2])/d,T=(a[0]*b[1]-a[1]*b[0])/d;
        const double z=Z*C,k=T/(C*(m+z)),A=B+k*z;
        y[0]=H/(n*C);y[1]=G/C;y[2]=k;y[3]=z;y[4]=A;
        y[5]=R*C;y[6]=C;y[7]=C*la;y[8]=-(1.+z)/((m-1.)*A);
        y[9]=T;y[10]=d;
    }
};
#ifdef __CUDACC__
extern "C" __global__ void size5(const double*x,const double*p,double*y,int n){
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
#else
extern "C" void size5(const double*x,const double*p,double*y,int n){
    for(int i=0;i<n;++i){
#endif
    Size5 v;v.eval(x+10*i,p,y+11*i);
#ifndef __CUDACC__
    }
#endif
}
