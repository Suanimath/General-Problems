// Fixed f and f-number per row. Slots 33 and 34 are available when the
// two fictitious aperture samples are NOT blended. Scale the whole system
// first, preserving all direction cosines in the fixed f-number trials.
DEV void dilation6(Lens&v,double target,double ratio){
    double s=target/v.a[33];
    for(int k=0;k<16;k++){v.a[k]/=s;v.a[k+16]*=s;}
    v.a[33]=target;v.a[34]=ratio;
    double z[NZ];
    encode(v,z);chart(v,z);
}
KERNEL void grow6(Lens*states,const Lens*ref,const double*spec,int j,int m){
    int b=blockIdx.x;
    double v=double(j)/m;
    double f=ref->a[33]+v*(spec[2*b]-ref->a[33]);
    double no=ref->a[34]+v*(spec[2*b+1]-ref->a[34]);
    dilation6(states[b],f,no);
}
KERNEL void scaleprobes6(const Lens*ref,Lens*states,double h){
    int b=threadIdx.x;
    Lens& x=states[b];x=*ref;
    double t=(b%2?-1.:1.)*(b/4?.5:1.)*h;
    double f=ref->a[33],no=ref->a[34];
    int k=(b/2)%2;
    dilation6(x,f+(k?0.:t),no+(k?t:0.));
}
KERNEL void prices6(const double*C,const Quality*Q,const Step*steps,double h,double*prices){
    int t=threadIdx.x,k=2*t;
    double dh=(t<2?2.:1.)*h;
    double val=(Q[k].v-Q[k+1].v)/dh,env=(Q[k].aligned-Q[k+1].aligned)/dh;
    double x=0.,th=0.,ttl=0.,bfd=0.,cap=0.,air=0.,dist=0.;
    for(int i=0;i<NC;i++){
        double u=-2.*steps->mu[i]*(C[k*NC+i]-C[(k+1)*NC+i])/dh;
        x+=u;
        if(i<31)cap+=u;
        else if(i<59){
            int surf=(i-31)/2;
            if(surf>=5)surf++;
            if(surf%2)air+=u;else th+=u;
        }
        else if(i==59)bfd+=u;
        else if(i==60)ttl+=u;
        else dist+=u;
    }
    double*out=prices+12*t;
    out[0]=val;out[1]=env;out[2]=x;out[3]=val+x;
    out[4]=ttl;out[5]=th;out[6]=bfd;out[7]=cap;out[8]=air;out[9]=dist;
    out[10]=Q[k].bad+Q[k+1].bad;out[11]=steps->stationarity;
}
KERNEL void scalecheck6(const Lens*L,double*out){
    int b=blockIdx.x;
    const Lens&v=L[b];
    double A=1.,C=0.,n=1.,ax=0.,ttl=0.;
    for(int i=0;i<16;i++){
        if(i==5)continue;
        if(i==6)ax=A;
        double m=(i&1)?1.:v.n[3*(i/2)+1];
        C-=(m-n)*v.a[i]*A;
        A+=v.a[16+i]*C/m;ttl+=v.a[16+i];n=m;
    }
    double f=-1./C,F=f*ax/(2.*v.a[32]);
    out[5*b]=f;out[5*b+1]=F;out[5*b+2]=ttl;
    out[5*b+3]=f-v.a[33];out[5*b+4]=F-v.a[34];
}
