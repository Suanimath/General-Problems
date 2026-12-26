// Included in a local copy of operators.cu immediately before crop().
// NGRID, PAD and SCALE are compile-time constants. Input fields are [y,x].
extern "C" __global__ void products(
        int B,int N,int R,int F,const double *v,const double*,const double*,double *out){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*R)return;
    int b=i/R,p=i%R;
    const double *u=v+b*F*R+p;
    int channels=F/2+1;
    double *s=out+b*channels*R+p;
    double x=u[0],y=u[R];
    double a=x*x-y*y,xy=x*y;
    if(F>2){
        double l=u[2*R],r=u[3*R];
        double t=x*r-y*l;
        a+=2.*(x*l-y*r);
        xy+=x*r+y*l;
        s[(channels-1)*R]=t;
        if(F>4){
            double j=u[4*R],k=u[5*R];
            t+=2.*(x*k-y*j);
            a+=2.*(x*j-y*k)+(l*l-r*r);
            xy+=x*k+y*j+l*r;
            s[(channels-2)*R]=t;
            if(F>6){
                double g=u[6*R],h=u[7*R];
                s[2*R]=t+3.*(x*h-y*g)+(l*k-r*j);
                a+=2.*(x*g-y*h+l*j-r*k);
                xy+=x*h+y*g+l*k+r*j;
            }
        }
    }
    s[0]=a;
    s[R]=xy;
}

__device__ inline Z assemble(int code,int j,int b,int P,int off,const Z *spectrum){
    int xi=j%(NGRID/2+1),yi=j/(NGRID/2+1);
    if(yi>NGRID/2)yi-=NGRID;
    double x=xi,y=yi;
    int d=(code==2 || code==3)?code:0;
    const Z *s=spectrum+b*(d+2)*P+off;
    Z z=add(times(s[0],x*y),times(s[P],y*y-x*x));
    if(d){
        double q=x*x+y*y;
        Z t=s[3*P];
        if(d==3)t=add(t,times(s[4*P],-SCALE*q/3.));
        z=add(z,times(add(s[2*P],times(t,-SCALE*q/2.)),-q));
    }
    return z;
}
