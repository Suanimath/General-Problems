// The extra two backward variations give the slope derivative exactly.
extern "C" __global__ void mixed(const double*z,const double*g,const double*nodes,const double*angles,
                   int B,int n,double*out,double*checks){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=B*3*n)return;
    int id=j/(3*n),wave=(j/n)%3;
    const double*q=nodes+4*(j%n);
    shell::Lens L;
    z+=id*9;g+=id*6;
    L.init(z,g);
    int fi=int(q[3]);
    double si=angles[2*fi],co=angles[2*fi+1],x[18]={},y[18]={},r1=0.,r2=0.;
    bool valid=L.A>.2&&L.A<30.&&z[3]>0.&&z[5]>0.&&z[4]>-1.;
    if(valid)valid=L.trace(g,wave,q,si,co,x,y,true,&r1,&r2);
    checks+=4*j;
    checks[0]=sqrt(r1);checks[1]=sqrt(r2);checks[2]=L.A*L.f;checks[3]=valid?0.:1.;
    y[0]-=L.f*si;
    out+=28*j;
    #pragma unroll
    for(int i=0;i<14;i++){
        int k=i+(i>=8?2:0);
        out[i]=valid?x[k]:0.;out[14+i]=valid?y[k]:0.;
    }
}

// Feed a physical Jacobian into the same step/penalty logic as the reference.
// The projected Hessian block is recovered after the Cholesky solve eliminates
// focus. Retain the former linearization if the detector bound would be active.
extern "C" __global__ void remap(const double*M,const double*checks,const double*z,int B,double*out){
    using namespace shell;
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=B)return;
    M+=196*id;checks+=id*4;out+=40*id;z+=9*id;
    bool valid=checks[3]==0.&&M[105]>1.e-6;
    double h=valid?M[105]:1.;
    double D=valid?-M[7]/h:0.;
    bool freely=valid&&checks[2]+.1*(z[6]+D)>=60.;
    if(!freely)D=0.;
    double e[8]={};
    #pragma unroll
    for(int i=1;i<=6;i++)e[i]=M[14*(7+i)]+D*M[14*(7+i)+7];
    #pragma unroll
    for(int i=0;i<8;i++){
        #pragma unroll
        for(int j=0;j<=i;j++){
            double a=M[14*i+j];
            if(i>=1&&i<=6)a+=D*M[14*(7+i)+j];
            if(j>=1&&j<=6)a+=D*M[14*i+7+j];
            if(j>=1&&i<=6){
                a+=D*D*M[14*(7+i)+7+j];
                if(freely)a+=e[i]*e[j]/h;
            }
            out[sub(i,j)]=valid?a:0.;
        }
    }
    out[36]=checks[0];out[37]=checks[1];out[38]=checks[2];out[39]=valid?1.:0.;
}

namespace shell {
RAY int pos(int j,int k){return j<k?sub(k,j):sub(j,k);}
RAY double reduced_g(const double*m,int j){
    return m[sub(j+1,0)]-m[28+j+1]*m[28]/m[35];
}
RAY bool interior(const double*z,const double*m){
    return z[0]>2.e-8&&z[3]>.200003&&z[4]>2.e-6&&z[5]>.200003&&
         m[39]>1.e-4&&m[35]>1.e-6&&fabs(m[37]-m[0])<1.e-9;
}
RAY void remember(double*cache,const double*best,const double*trial,
                  const double*old,const double*now,int width){
    if(!interior(best,old)||!interior(trial,now)){cache[0]=0.;return;}
    double scale[7];scales(scale);
    double tmp[12];double val=0.,norm=0.;
    #pragma unroll
    for(int j=0;j<6;j++){
        double d=(trial[j]-best[j])/scale[j];
        double y=reduced_g(now,j)-reduced_g(old,j);
        tmp[j]=d;tmp[6+j]=y;
        val+=d*y;norm+=d*d;
    }
    if(!(val>1.e-18&&norm<.16&&norm>1.e-24))return;
    int n=int(cache[0]);
    if(n==width){
        for(int j=0;j<12*(n-1);j++)cache[j+1]=cache[j+13];
        n--;
    }
    for(int j=0;j<12;j++)cache[1+12*n+j]=tmp[j];
    cache[0]=n+1;
}
RAY int correct(double*work,const double*cache){
    int success=0;
    for(int j=0;j<int(cache[0]);j++){
        const double*d=cache+1+j*12,*y=d+6;
        double t[6],den=0.,trueDen=0.;
        #pragma unroll
        for(int i=0;i<6;i++){
            t[i]=0.;
            #pragma unroll
            for(int l=0;l<6;l++)
                t[i]+=(work[pos(i+1,l+1)]-work[29+i]*work[29+l]/work[35])*d[l];
            den+=t[i]*d[i];trueDen+=y[i]*d[i];
        }
        if(!(den>0.&&trueDen>.08*den&&trueDen<8.*den))continue;
        #pragma unroll
        for(int i=0;i<6;i++){
            #pragma unroll
            for(int l=0;l<=i;l++)work[sub(i+1,l+1)]+=y[i]*y[l]/trueDen-t[i]*t[l]/den;
        }
        success++;
    }
    return success;
}
}
extern "C" __global__ void curved_step(double*trial,const double*g,double*mat,double*state,
                 int B,int begin,int last,double penalty,double lambda,double cap,int width){
    using namespace shell;
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=B)return;
    trial+=9*id;state+=96*id;g+=6*id;mat+=40*id;
    double fresh[40],*m=state+9,*best=state,*cache=state+53;
    bool ok=process(mat,trial,g,penalty,fresh);
    if(begin){
        for(int j=0;j<9;j++)best[j]=trial[j];
        m[0]=1.e21;state[49]=lambda;state[50]=0.;state[51]=0.;state[52]=0.;
        m[37]=1.e21;m[38]=1.e12;m[39]=-1.e12;cache[0]=0.;state[94]=0.;
    }
    bool accept=ok&&(begin||fresh[0]<=m[0]);
    double gain=accept?(m[0]-fresh[0])/fmax(1.e-15,state[50]):0.;
    if(accept){
        if(!begin&&width&&m[0]<1.e16)remember(cache,best,trial,m,fresh,width);
        for(int j=0;j<9;j++)best[j]=trial[j];
        best[6]+=fresh[36];
        for(int j=0;j<40;j++)m[j]=fresh[j];
    }
    if(!begin){
        if(accept)state[51]++;else state[52]++;
        double scale=!accept?6.:(gain<.2?2.5:(gain>.72?.28:.85));
        state[49]=fmax(1.e-10,fmin(1.e7,state[49]*scale));
    }
    if(!last&&m[0]<1.e16){
        if(width&&cache[0]>0.&&interior(best,m)){
            double work[40];
            for(int j=0;j<40;j++)work[j]=m[j];
            int changed=correct(work,cache);
            if(changed&&step(work,best,state[49],cap,trial,state[50])){
                state[94]+=changed;return;
            }
        }
        if(step(m,best,state[49],cap,trial,state[50]))return;
    }
    for(int j=0;j<9;j++)trial[j]=best[j];
}

