// Directed F-C bound by oriented area. The drift term is taken before
// the next face. Differential index expressions remain interval-valued.
DX int gate(Camera &L,const double*chart,bool rev,I&area,I&test){
    I f1;
    area=I(0.);test=I(0.);
    if(!L.lens(chart,f1))return -1;
    if(rev?f1.b<=0.:f1.a>=0.)return 1;
    I m(L.m[1]);
    I f2=(m-I(1.))*(L.c[2]-L.c[3]+(m-I(1.))*L.t[2]*L.c[2]*L.c[3]/m);
    if(rev?f2.a>=0.:f2.b<=0.)return 2;
    if(L.t[3].b<60.)return 3;
    I a(1.),v,b(1.),u;
    I F[5]={1.,L.n[0],1.,L.m[0],1.},C[5]={1.,L.n[2],1.,L.m[2],1.};
    for(int i=0;i<4;i++){
        I j=F[i+1]-F[i],k=C[i+1]-C[i];
        area=area+(j-k)*L.c[i]*a*b;
        v=v-j*L.c[i]*a;u=u-k*L.c[i]*b;
        if(i==3)break;
        area=area+L.t[i]*(C[i+1]-F[i+1])*v*u/(F[i+1]*C[i+1]);
        a=a+L.t[i]*v/F[i+1];b=b+L.t[i]*u/C[i+1];
    }
    test=v*u*I(.1);
    if(!area.valid()||!test.valid())return -1;
    if(area.minsq()>test.maxsq())return 4;
    return 0;
}

extern "C" __global__ void screen(const double*x,const double*g,const int*p,
            const int*idx,int N,int half,int*code,double*cert){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    Camera L;L.data(x,g,p+2*idx[i]);I a,t;
    code[i]=gate(L,x,idx[i]>=half,a,t);
    cert[4*i]=a.a;cert[4*i+1]=a.b;
    cert[4*i+2]=t.a;cert[4*i+3]=t.b;
}

DX bool propagate(Camera&L,const double*x,int k,I X,I Y,I si,I co,int mode,I&xout,I&yout){
    couplet::V<I> img;
    couplet::Path<I> path;
    if(!path.trace({I(L.n[k]),I(L.n[1])},{I(L.m[k]),I(L.m[1])},
         L.c,L.t,L.f,loadI(x+12),{X,Y},si,co,mode!=0,img))return false;
    xout=img.x;yout=img.y;
    return xout.valid()&&yout.valid();
}

extern "C" __global__ void axial(const double*x,const double*g,const int*p,
                int N,const double*rad,int mode,double*out){
    int i=blockIdx.x,z=threadIdx.x;
    if(i>=N||z>=48)return;
    Camera L;L.data(x,g,p+2*i);
    I pf,hh,zz;
    bool ok=L.lens(x,pf)&&propagate(L,x,z%3,loadI(rad+(z/3)*3),I(0.),I(0.),I(1.),mode,hh,zz);
    out[i*48+z]=ok?__dmul_rd(rad[(z/3)*3+2],hh.minsq()):0.;
}

extern "C" __global__ void raybox(const double*x,const double*g,const int*p,int N,
         const double*nodes,const double*a,int mode,double*out){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    int j=(z/3072)%3,k=(z/1024)%3,q=z%1024,i=z/9216;
    if(i>=N)return;
    Camera L;L.data(x,g,p+2*i);
    I pf,h,u;
    bool ok=L.lens(x,pf)&&propagate(L,x,k,I(6.25)*I(nodes[3*q]),I(6.25)*I(nodes[3*q+1]),
          loadI(a+4*j),loadI(a+4*j+2),mode,h,u);
    double*v=out+4*z;
    // Inverse interval flags a failed trace. Its weight can be dropped in
    // a nonnegative variance bound minimised over the remaining points.
    v[0]=ok?h.a:1.;v[1]=ok?h.b:0.;
    v[2]=ok?u.a:1.;v[3]=ok?u.b:0.;
}

// For each scalar coordinate minimise the weighted distance to a product
// of intervals, up to a common shift. The selected shift need not be exact.
extern "C" __global__ void clipnorm(const double*boxes,const double*nodes,
                                    int N,int steps,double*out){
    int t=threadIdx.x,i=blockIdx.x/6,slot=blockIdx.x%6;
    if(i>=N)return;
    int u=slot/2,c=slot%2;
    __shared__ double sm[6][128];
    double l[24],h[24],w[24];
    I H,W;
    for(int b=0;b<24;b++){
        int k=b*128+t;
        const double*v=boxes+4*((3*i+u)*3072+k)+2*c;
        double y=nodes[3*(k%1024)+2];
        l[b]=v[0];h[b]=v[1];w[b]=(v[0]<=v[1])?y:0.;
        if(w[b]){H=H+I(v[0],v[1])*I(y);W=W+I(y);}
    }
    sm[0][t]=H.a;sm[1][t]=H.b;sm[2][t]=W.a;sm[3][t]=W.b;
    __syncthreads();
    for(int a=64;a>0;a/=2){
        if(t<a)for(int b=0;b<4;b+=2){
            sm[b][t]=__dadd_rd(sm[b][t],sm[b][t+a]);
            sm[b+1][t]=__dadd_ru(sm[b+1][t],sm[b+1][t+a]);
        }
        __syncthreads();
    }
    if(sm[2][0]<=0.){if(!t){out[2*blockIdx.x]=0.;out[2*blockIdx.x+1]=0.;}return;}
    W=I(sm[2][0],sm[3][0]);H=I(sm[0][0],sm[1][0])/W;
    double low=H.a,high=H.b;
    __syncthreads();
    for(int r=0;r<steps;r++){
        double mid=(low+high)*.5,s=0.;
        for(int b=0;b<24;b++)
            s+=w[b]*(fmax(l[b],fmin(mid,h[b]))-mid);
        sm[4][t]=s;
        __syncthreads();
        for(int a=64;a>0;a/=2){
            if(t<a)sm[4][t]+=sm[4][t+a];
            __syncthreads();
        }
        if(sm[4][0]>0.)low=mid;else high=mid;
        __syncthreads();
    }
    double mid=.5*(low+high),sum=0.;I slope;
    for(int b=0;b<24;b++)if(w[b]){
        double y=fmax(l[b],fmin(mid,h[b])),d=y-mid;
        I z=I(w[b])*I(d);
        slope=slope+z;
        sum=__dadd_rd(sum,(z*(I(2.)*(I(y)-I(mid))-I(d))).a);
    }
    sm[0][t]=slope.a;sm[1][t]=slope.b;sm[2][t]=sum;
    __syncthreads();
    for(int a=64;a>0;a/=2){
        if(t<a){
            sm[0][t]=__dadd_rd(sm[0][t],sm[0][t+a]);
            sm[1][t]=__dadd_ru(sm[1][t],sm[1][t+a]);
            sm[2][t]=__dadd_rd(sm[2][t],sm[2][t+a]);
        }
        __syncthreads();
    }
    if(!t){
        I y=I(sm[2][0])-I(2.)*I(sm[0][0],sm[1][0])*(H-I(mid));
        out[2*blockIdx.x]=y.valid()?fmax(y.a,0.):0.;
        out[2*blockIdx.x+1]=W.a;
    }
}

