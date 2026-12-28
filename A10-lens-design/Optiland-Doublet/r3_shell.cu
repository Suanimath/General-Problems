// A warp assembles the 8-by-8 normal matrix from the residual and
// gradients. Reflected directions are paired. These nodes do not include
// zero-weight field checks, which are reinstated in the final rerank.
namespace shell {
RAY double reduce(double a){
    #pragma unroll
    for(int k=16;k>0;k>>=1)a+=__shfl_xor_sync(0xffffffff,a,k);
    return a;
}
RAY double upper(double a){
    #pragma unroll
    for(int k=16;k>0;k>>=1)a=fmax(a,__shfl_xor_sync(0xffffffff,a,k));
    return a;
}
RAY double radius(double c,double r){
    return c*r*r/(1.+sqrt(fmax(1.e-10,1.-c*c*r*r)));
}
RAY void checks(const Lens&l,const double*g,double r1,double r2,double*d){
    double C[2];
    for(int i=0;i<2;i++){
        double n[5]={1.,g[2*i],1.,g[3+2*i],1.};
        double A=1.,p=0.;
        #pragma unroll
        for(int j=0;j<4;j++){
            p-=l.c[j]*(n[j+1]-n[j])*A;
            if(j<3)A+=l.t[j]*p/n[j+1];
        }
        C[i]=-A/p;
    }
    d[0]=C[0]-C[1];
    d[1]=l.t[3]-60.;
    double h=fmin(r1,r2);
    d[2]=l.t[1]+radius(l.c[2],h)-radius(l.c[1],h);
    d[3]=l.t[0]+radius(l.c[1],r1)-radius(l.c[0],r1)-1.;
    d[4]=l.t[2]+radius(l.c[3],r2)-radius(l.c[2],r2)-1.;
}
RAY int sub(int a,int b){return a*(a+1)/2+b;}
}
extern "C" __global__ void normal_rays(const double*z,const double*g,const double*nodes,const double*angles,
                      int B,int n,double*mat,int diagnostics,double*store){
    using namespace shell;
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(id>=B)return;
    z+=9*id;g+=6*id;
    Lens L;L.init(z,g);
    double history[36]={},r1=0.,r2=0.;
    bool valid=L.A>.2&&L.A<30.&&z[3]>0.&&z[5]>0.&&z[4]>-1.;
    for(int field=0;field<3;field++){
        double mean[8]={};
        double si=angles[2*field],co=angles[2*field+1];
        for(int offset=0;offset<3*n;offset+=32){
            int j=lane+offset,wave=j/n;
            double x[9]={},y[9]={},w=0.;
            if(wave<3){
                const double*q=nodes+(j%n)*3;w=q[2]/3.;
                if(valid)valid=L.trace(g,wave,q,si,co,x,y,true,&r1,&r2);
                if(diagnostics){
                    double*p=store+((id*3+field)*3*n+j)*16;
                    for(int h=0;h<8;h++){p[h]=x[h];p[8+h]=y[h];}
                }
                y[0]-=L.f*si;
            }
            #pragma unroll
            for(int a=0;a<8;a++){
                mean[a]+=w*y[a];
                #pragma unroll
                for(int b=0;b<=a;b++)history[sub(a,b)]+=(w/3.)*(x[a]*x[b]+y[a]*y[b]);
            }
        }
        #pragma unroll
        for(int a=0;a<8;a++)mean[a]=reduce(mean[a]);
        // Split the rank-one subtraction exactly over 32 lanes.
        #pragma unroll
        for(int a=0;a<8;a++){
            #pragma unroll
            for(int b=0;b<=a;b++)history[sub(a,b)]-=mean[a]*mean[b]/96.;
        }
    }
    double*out=mat+40*id;
    valid=__all_sync(0xffffffff,valid);
    #pragma unroll
    for(int k=0;k<36;k++){
        double m=reduce(history[k])*1.e6;
        if(lane==k%32)out[k]=valid?m:(k==0?1.e24:0.);
    }
    r1=upper(r1);r2=upper(r2);
    if(lane==0){
        out[36]=sqrt(r1);out[37]=sqrt(r2);out[38]=L.A*L.f;out[39]=valid?1.:0.;
    }
}


namespace shell {
// Trial merits use real paraxial F-C, approximate sampled apertures and
// a differentiable quadratic penalty only on violated inequalities.
RAY void scales(double*s){
    s[0]=.052;s[1]=.36;s[2]=.34;s[3]=1.5;s[4]=.052;s[5]=.42;s[6]=.6;
}
RAY void checks_at(const double*z,const double*g,double r1,double r2,double*v){
    Lens L;L.init(z,g);
    checks(L,g,r1,r2,v);
}
RAY bool process(double*mat,const double*z,const double*g,double penalty,double*out){
    if(!mat[39]||!(mat[35]>1.e-6&&mat[0]<1.e15))return false;
    double c[5];double r1=mat[36]*1.024,r2=mat[37]*1.024;
    checks_at(z,g,r1,r2,c);
    if(!(fabs(c[0])<5000.))return false;
    double h=mat[35],a=mat[28],D=-a/h;
    double off=c[1]+.1*D;
    double w=penalty*penalty;
    if(off<0.)D=-(a+.1*w*c[1])/(h+.01*w);
    if(!(fabs(D)<1.e4))return false;
    double s[8];scales(s+1);s[0]=1.;
    out[36]=D;
    out[37]=mat[0]+D*(2.*a+D*h);
    out[38]=c[0];out[39]=c[1]+.1*D;
    // Change the intercept of the linear least-squares model by D.
    for(int j=1;j<8;j++)mat[sub(j,0)]+=D*mat[28+j];
    mat[0]=out[37];mat[28]=h*D+a;
    // Weight and scale to physical increments of O(1).
    #pragma unroll
    for(int k=0;k<8;k++){
        #pragma unroll
        for(int j=0;j<=k;j++)out[sub(k,j)]=s[k]*s[j]*mat[sub(k,j)];
    }
    c[0]=.098-fabs(c[0]);c[1]+=.1*D;
    for(int j=0;j<5;j++){
        if(c[j]>=0.)continue;
        double v[8];v[0]=c[j];v[7]=j==1?.1*s[7]:0.;
        for(int k=0;k<6;k++){
            double h1=1.e-6*s[k+1],x[9],d[5];
            for(int l=0;l<9;l++)x[l]=z[l];
            x[k]+=h1;x[6]+=D;
            checks_at(x,g,r1,r2,d);
            double dep=j==0?.098-fabs(d[0]):d[j];
            v[1+k]=(dep-c[j])*1.e6;
        }
        double mult=w*(j==0?4.:j==1?1.:16.);
        for(int k=0;k<8;k++){
            for(int l=0;l<=k;l++)out[sub(k,l)]+=mult*v[k]*v[l];
        }
    }
    return out[0]<1.e15&&out[0]>-1.e-6;
}
RAY bool step(double*m,const double*origin,double lambda,double cap,double*trial,double&drop){
    double h[7][7],rhs[7],s[7],v[7];scales(s);
    // In this chart refocus is unregularized. Eliminate any coordinates
    // violating a lower bound and solve on the remaining face again.
    double low[7]={1.e-8,-1.e3,-1.e3,.200001,.0000004,.200001,-200.};
    bool keep[7];
    #pragma unroll
    for(int j=0;j<7;j++){v[j]=0.;keep[j]=false;}
    for(int turn=0;turn<5;turn++){
        #pragma unroll
        for(int j=0;j<7;j++){
            rhs[j]=-m[sub(j+1,0)];
            #pragma unroll
            for(int k=0;k<7;k++){
                double q=m[sub((k<j?j:k)+1,(k<j?k:j)+1)];
                if(keep[k])rhs[j]-=q*v[k];
                if(k<=j)h[j][k]=(keep[k]||keep[j])?double(k==j):q+double(j==k&&j<6)*lambda;
            }
            if(keep[j])rhs[j]=v[j];
        }
        #pragma unroll
        for(int j=0;j<7;j++){
            #pragma unroll
            for(int k=0;k<=j;k++){
                double a=h[j][k];
                #pragma unroll
                for(int l=0;l<k;l++)a-=h[j][l]*h[k][l];
                if(j==k){
                    if(!(a>0.))return false;
                    h[j][j]=sqrt(a);
                }else h[j][k]=a/h[k][k];
            }
            #pragma unroll
            for(int k=0;k<j;k++)rhs[j]-=h[j][k]*rhs[k];
            rhs[j]/=h[j][j];
        }
        #pragma unroll
        for(int j=6;j>=0;j--){
            double x=rhs[j];
            #pragma unroll
            for(int k=j+1;k<7;k++)x-=h[k][j]*v[k];
            v[j]=x/h[j][j];
        }
        bool done=true;
        #pragma unroll
        for(int j=0;j<7;j++){
            double minstep=(low[j]-origin[j])/s[j];
            if(!keep[j]&&v[j]<minstep){
                keep[j]=true;done=false;v[j]=minstep;
            }
        }
        if(done)break;
    }
    double length=0.;
    for(int j=0;j<6;j++)length+=v[j]*v[j];
    double scale=fmin(1.,cap/sqrt(fmax(1.e-12,length)));
    for(int j=0;j<7;j++){
        v[j]*=scale;trial[j]=fmax(low[j],origin[j]+s[j]*v[j]);
    }
    drop=0.;
    for(int j=0;j<7;j++){
        double x=2.*m[sub(j+1,0)]+v[j]*m[sub(j+1,j+1)];
        for(int l=0;l<j;l++)x+=2.*v[l]*m[sub(j+1,l+1)];
        drop-=x*v[j];
    }
    return isfinite(drop);
}
}
// State per pair: best z[9], normal[40], lambda, predicted drop,
// successful steps, rejected steps. The trial array never holds a best.
extern "C" __global__ void take_step(double*trial,const double*g,double*mat,double*state,
             int B,int begin,int last,double penalty,double lambda,double cap){
    using namespace shell;
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B)return;
    trial+=9*id;state+=53*id;g+=6*id;mat+=40*id;
    double fresh[40],*m=state+9,*best=state;
    bool ok=process(mat,trial,g,penalty,fresh);
    if(begin){
        for(int h=0;h<9;h++)best[h]=trial[h];
        m[0]=1.e21;state[49]=lambda;state[50]=0.;state[51]=0.;state[52]=0.;
        m[37]=1.e21;m[38]=1.e12;m[39]=-1.e12;
    }
    bool accept=ok&&(begin||fresh[0]<=m[0]);
    double gain=accept?(m[0]-fresh[0])/fmax(1.e-15,state[50]):0.;
    if(accept){
        for(int h=0;h<9;h++)best[h]=trial[h];
        best[6]+=fresh[36];
        for(int h=0;h<40;h++)m[h]=fresh[h];
    }
    if(!begin){
        if(accept)state[51]++;else state[52]++;
        double scale=!accept?6.:(gain<.2?2.5:(gain>.72?.28:.85));
        state[49]=fmax(1.e-10,fmin(1.e7,state[49]*scale));
    }
    if(!last&&m[0]<1.e16&&step(m,best,state[49],cap,trial,state[50]))return;
    for(int k=0;k<9;k++)trial[k]=best[k];
}

