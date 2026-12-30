// Two genuine skew rays at one field. x_i is the aimed entrance x.
// At any image on x=0, Y=-x_i sin(theta)/q_ix and
// b=R-(H_ix+(R+t)p_ix)/q_ix. Equality of both images requires
// Delta(qx/x_i)=Delta((Hx+(R+t)px)/x_i)=0. The second is affine
// in the last thickness if d-line system power is constrained.
struct D6Join {
    XState before[2];
    double n[2],a,c,m,f,xi[2],sine;
    int calls;
    FDEV bool setup(const double*Z,const double*G,int ray){
        double S[10];
        if(!(Z[0]>=0.&&model_atlas(Z,G,S)))return false;
        m=G[4];f=S[9];
        a=1.;c=0.;calls=0;
        for(int j=0;j<2;j++){
            double v=j?1.:G[1],u=j?G[1]:1.;
            c-=(v-u)*S[j]*a;a+=S[4+j]*c/v;
        }
        double theta=(ray/6?1.5:3.)*.017453292519943295;
        sine=sin(theta);
        for(int k=0;k<2;k++){
            int j=ray%6,w=1;
            double x=.713,y=.41;
            if(j<4){
                w=j==2?k:j==3?1+k:2*k;
                y=(j==1||j==3)?-.469:.469;
            }else if(j==4){
                x=.525;y=k?-.71:.71;
            }else{
                x=k?.35:.92;y=.24;
            }
            xi[k]=6.25*x;
            XState q={{xi[k],6.25*y,0.},{0.,sine,cos(theta)}};
            for(int h=0;h<2;h++){
                XStep t;
                if(!xStep(q,S[h],h?1.:G[w],S[4+h],t,true))return false;
            }
            before[k]=q;n[k]=G[3+w];
        }
        return true;
    }
    // Impose the specified difference of normal angular momenta.
    // For calibration only, use a known thickness and return both targets.
    __device__ __noinline__ bool eval(double z,double du,double dq,double known,double*out){
        ++calls;
        XState inside[2];double B[2],K[2];
        double C=c-(m-1.)*z*a;
        for(int k=0;k<2;k++){
            XState q=before[k];XStep j;
            if(!xStep(q,z,n[k],0.,j,true))return false;
            inside[k]=q;
            B[k]=(q.x.x*q.p.z-q.x.z*q.p.x)/xi[k];
            K[k]=q.p.x/xi[k];
        }
        double den=C+1./f,w=C/m+1./f;
        if(!(fabs(den)>1.e-9&&fabs(w)>1.e-10&&fabs(K[0]-K[1])>1.e-10))return false;
        double o=(du-B[0]+B[1])/(K[0]-K[1]);
        double t=known>0.?known:(o*den+(m-1.)*a)/w;
        if(!(t>2.000001&&t<=260.))return false;
        double R=(1.-m)*(a+t*C/m)/den;
        if(!(fabs(R)>1.e-4&&a+t*C/m>.1))return false;
        double qx[2],b[2],y[2],J=0.;
        for(int i=0;i<2;i++){
            XState q=inside[i];q.x.z-=t;
            XStep last;
            if(!xStep(q,1./R,1.,0.,last,true)||fabs(q.p.x)<1.e-8)return false;
            double h=-q.x.x/q.p.x;
            if(!(h>0.))return false;
            qx[i]=q.p.x/xi[i];b[i]=q.x.z+h*q.p.z;y[i]=q.x.y+h*q.p.y;
            J=fmax(J,fabs((b[i]-R)*qx[i]+B[i]+(t+R)*K[i]));
            J=fmax(J,fabs(y[i]*qx[i]+sine));
        }
        out[0]=(B[0]-B[1])+(t+R)*(K[0]-K[1])-du;
        out[1]=qx[0]-qx[1]-dq;
        out[2]=t;out[3]=b[0]-b[1];out[4]=y[0]-y[1];out[5]=J;out[6]=z;
        return isfinite(out[0]+out[1]+J);
    }
    __device__ __noinline__ bool refine(double lo,double hi,double left,double right,double du,double dq,double*out){
        for(int k=0;k<39;k++){
            double h=left/(left-right);
            if(k%4==3||h<.015||h>.985)h=.5;
            double mid=lo+(hi-lo)*h;
            if(!eval(mid,du,dq,0.,out))return false;
            double q=out[1];
            if(fabs(q)<8.e-15)return fabs(out[0])<1.e-10;
            if(q*left<0.){hi=mid;right=q;}
            else{left=q;lo=mid;}
        }
        return fabs(out[0])<1.e-10&&fabs(out[1])<1.e-12;
    }
};
KERN void djControl(const double*X,const double*G,double*out,int*bad){
    int i=threadIdx.x;if(i>=24)return;
    const double*z=X+9*(i/12),*g=G+6*(i/12);
    D6Join d;double*u=out+11*i,q[7],s[7];
    if(!(d.setup(z,g,i%12)&&d.eval(.01*z[2],0.,0.,10.*z[5],u)
          &&d.eval(.01*z[2],u[0],u[1],0.,q))){atomicAdd(bad,1);return;}
    u[7]=fabs(q[2]-10.*z[5]);u[8]=fabs(q[0]);u[9]=fabs(q[1]);
    u[10]=d.eval(.01*z[2],0.,0.,0.,s)?s[2]:-1.;
    if(!(u[7]<1.e-6&&u[8]<1.e-10&&u[9]<1.e-10))atomicAdd(bad,1);
}
KERN void djTry(int N,int start,int count,int mode,double frac,double span,const double*target,
    const double*X,const double*G,double*row,int*meter){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    id+=start;
    int group=id/N,i=id%N,b=group/2,k=i%12,h=(2*group+1)*N+i;
    const double*z=X+9*h,*g=G+6*h;
    double*v=row+16*id;
    v[0]=v[1]=1.e75;
    int*stat=meter+group*10;atomicAdd(stat,1);
    D6Join d;
    double S[10];
    if(!d.setup(z,g,k)||!model_atlas(z,g,S))return;
    int nr=0;double para=S[7]-.1*z[6];
    v[0]=screen6sg(S,g,10,nr);v[2]=10.*(S[7]-para);v[4]=.01*z[2];v[6]=10.*z[5];
    v[14]=k;
    atomicAdd(stat+1,nr);if(v[0]<1.e40)atomicAdd(stat+2,1);
    double cur[7];
    if(!d.eval(v[4],0.,0.,v[6],cur))return;
    atomicAdd(stat+3,1);
    const double*goal=mode?target+11*(12*b+k):cur;
    double du=frac*goal[0],dq=frac*goal[1];
    bool have=false;double x=0.,prev=0.,last=-1.;
    int roots=0,flights=0,tests=0;
    #pragma unroll 1
    for(int o=-18;o<=18;o++){
       double u=o/18.,h=v[4]+span*u*fabs(u);
       double r[7];
       if(!d.eval(h,du,dq,0.,r)){have=false;continue;}
       if(have&&prev*r[1]<=0.){
           tests++;double a[7];
           if(d.refine(x,h,prev,r[1],du,dq,a)&&fabs(a[6]-last)>1.e-9){
                last=a[6];roots++;
                double u[9];for(int j=0;j<9;j++)u[j]=z[j];
                u[2]=100.*a[6];u[5]=.1*a[2];
                if(model_atlas(u,g,S)){
                    double ref=S[7]-.1*u[6];
                    int t=0;double m=screen6sg(S,g,10,t);flights+=t;
                    if(m<v[1]){
                        v[1]=m;v[3]=10.*(S[7]-ref);v[5]=a[6];v[7]=a[2];
                        for(int j=0;j<6;j++)v[8+j]=a[j];
                    }
                }
           }
       }
       x=h;prev=r[1];have=true;
    }
    v[15]=roots;
    atomicAdd(stat+4,d.calls);atomicAdd(stat+5,tests);atomicAdd(stat+6,roots);
    atomicAdd(stat+7,roots>1);atomicAdd(stat+8,flights);atomicAdd(stat+9,v[1]<1.e40);
}

KERN void djChoose(int N,int L,int salt,const double*X,const double*G,const int*ids,const double*rows,
         double*out,double*glass,int*pair,int*slot,int*index,int*fail){
   int chunk=blockIdx.y,j=blockIdx.x,t=threadIdx.x,arm=chunk%2,group=chunk/2;
   int best=-1;double score=1.e50;
   for(int u=t;u*L<N;u+=128){
        int i=u*L+(j+37*u+salt)%L;
        if(i>=N)continue;
        int k=N*group+i;const double*r=rows+16*k;
        if(!(r[0]<1.e40&&r[1]<1.e40))continue;
        if(before6(r[arm],i,score,best)){best=i;score=r[arm];}
   }
   __shared__ double val[128];__shared__ int ix[128];
   minimum6(score,best,val,ix);
   if(t)return;
   int i=ix[0];if(i<0){atomicAdd(fail,1);return;}
   int d=chunk*L+j,k=group*N+i,h=(group*2+1)*N+i;
   index[d]=k;
   for(int u=0;u<9;u++)out[d*9+u]=X[h*9+u];
   out[d*9+2]=100.*rows[k*16+4+arm];
   out[d*9+5]=.1*rows[k*16+6+arm];out[d*9+6]=rows[k*16+2+arm];
   for(int u=0;u<6;u++)glass[6*d+u]=G[6*h+u];
   for(int u=0;u<2;u++)pair[2*d+u]=ids[2*h+u];
   slot[d]=10;
}

