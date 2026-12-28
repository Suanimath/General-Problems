// Free common sensor. Build centre-referenced positions and slopes,
// each affine in the same eight coordinates plus an outward error.
extern "C" __global__ void slopes(const double*x,const double*glass,int n,
                  const double*pad,const double*ang,int axial,double*out){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int length=axial?16:1072,q=id%length,k=(id/length)%3,i=id/(length*3);
    if(i>=n)return;
    const double*row=pad+5*q;
    int f=int(row[4]);
    I si=f?loadI(ang+4*f):I(0.),co=f?loadI(ang+4*f+2):I(1.);
    double*p=out+(axial?38:76)*id;
    ApertureModel A;couplet::V<AM> h;
    couplet::Path<AM> ray;
    bool ok=A.open(x,glass+6*i)&&ray.trace(
          {A.gm[k],A.gm[1]},{A.gm[3+k],A.gm[4]},A.c,A.t,A.f,A.delta,
          {AM(loadI(row)),AM(loadI(row+2))},AM(si),AM(co),true,h);
    if(ok){
        AM r=inverseAM(ray.w),sx=ray.p.x*r,sy=ray.p.y*r;
        ok=h.x.range().valid()&&h.y.range().valid()&&sx.range().valid()&&sy.range().valid();
        if(ok){
            saveA(p,h.x);saveA(p+19,sx);
            if(!axial){saveA(p+38,h.y);saveA(p+57,sy);}
        }
    }
    if(!ok){p[18]=-1.;if(!axial)p[56]=-1.;}
}
DX const double* selected(const double*data,int idx,int q,int f,int c,int axis,
             const int*perm,const double*dir,const double*nodes,const double*rad,I&s,I&w){
    if(axis){
        s=I(1.);w=I(rad[3*(q%16)+2]);
        return data+(idx*48+q)*38;
    }
    int v=q%1024,k=q/1024;
    int pos=f==0?v/64:16+(f-1)*528+perm[2*v];
    s=f==0?loadI(dir+4*v+2*c):I(c==0&&perm[2*v+1]?-1.:1.);
    w=I(nodes[3*v+2]);
    return data+((idx*3+k)*1072+pos)*76+(f?38*c:0);
}
DX AM scaledAM(const double*p,I s){
    AM a(loadI(p)*s);
    for(int j=0;j<8;j++)a.g[j]=s*loadI(p+2*j+2);
    a.err=outmul(absmax(s),p[18]);
    return a;
}
DX AM scaleBy(I s,const AM&a){
    AM u(s*a.c);
    for(int j=0;j<8;j++)u.g[j]=s*a.g[j];
    u.err=outmul(absmax(s),a.err);
    return u;
}
DX I collapse(I a,double*lo,double*hi){
    int t=threadIdx.x;
    lo[t]=a.a;hi[t]=a.b;__syncthreads();
    for(int u=32;u;u/=2){
        if(t<u){lo[t]=__dadd_rd(lo[t],lo[t+u]);hi[t]=__dadd_ru(hi[t],hi[t+u]);}
        __syncthreads();
    }
    I b(lo[0],hi[0]);__syncthreads();return b;
}
DX void storeI(double*p,I z){p[0]=z.a;p[1]=z.b;}
// The trial vectors are two centred images evaluated at the box centre.
// Only those two vectors need explicit centring in the scalar products.
extern "C" __global__ void products(const double*data,int n,const int*perm,const double*dir,
                     const double*nodes,const double*rad,int axis,double*out){
    int t=threadIdx.x,i=blockIdx.x/(axis?1:6),f=axis?0:(blockIdx.x/2)%3,c=axis?0:blockIdx.x%2;
    if(i>=n)return;
    __shared__ double lo[64],hi[64];
    int N=axis?48:3072;
    I mass,ma,mb;
    for(int q=t;q<N;q+=64){
        I s,w;
        const double*p=selected(data,i,q,f,c,axis,perm,dir,nodes,rad,s,w);
        if(p[18]<0.)continue;
        mass=mass+w;
        if(!axis){ma=ma+(w*s)*loadI(p);mb=mb+(w*s)*loadI(p+19);}
    }
    mass=collapse(mass,lo,hi);
    if(!axis&&mass.a>0.){
        ma=collapse(ma,lo,hi)/mass;mb=collapse(mb,lo,hi)/mass;
    }
    AM z[4];
    for(int q=t;q<N;q+=64){
        I s,w;
        const double*p=selected(data,i,q,f,c,axis,perm,dir,nodes,rad,s,w);
        if(p[18]<0.)continue;
        AM a=scaledAM(p,s),b=scaledAM(p+19,s);
        a.c=a.c-ma;b.c=b.c-mb;
        I m=w*a.c,r=w*b.c;
        z[0]=z[0]+scaleBy(m,a);
        z[1]=z[1]+scaleBy(m,b);
        z[2]=z[2]+scaleBy(r,a);
        z[3]=z[3]+scaleBy(r,b);
    }
    double*base=out+blockIdx.x*78;
    for(int j=0;j<4;j++){
        double*p=base+19*j;
        I sum=collapse(z[j].c,lo,hi);
        if(!t)storeI(p,sum);
        for(int h=0;h<8;h++){
            sum=collapse(z[j].g[h],lo,hi);
            if(!t)storeI(p+2+2*h,sum);
        }
        sum=collapse(I(z[j].err),lo,hi);
        if(!t)p[18]=sum.b;
    }
    if(!t)storeI(base+76,mass);
}
extern "C" __global__ void eliminate(const double*data,int n,int axis,double limit,double*out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int m=axis?1:6;
    AM z[4];double w=4.;
    for(int j=0;j<m;j++){
        const double*p=data+78*(m*i+j);
        w=fmin(w,p[76]);
        for(int h=0;h<4;h++)z[h]=z[h]+scaledAM(p+19*h,I(1.));
    }
    double*q=out+8*i;
    q[0]=0.;q[1]=w;q[2]=0.;q[3]=0.;q[4]=0.;q[5]=0.;q[6]=0.;q[7]=0.;
    if(!pos(z[3]))return;
    I H=z[3].c,B=z[1].c;
    I centre=z[0].c-sq(B)/H;
    AM scale=z[1]/z[3];
    AM bound=scaleBy(I(2.),z[0]-scale*z[2])-AM(centre)-scaleBy(H,sq(scale-AM(B/H)));
    I coeff=I(2500.)/I(9.);
    I loss=bound.range()*coeff;
    I radius=root(H*I(limit)/coeff);
    I refocus=(I(-radius.b,radius.b)-z[2].range())/z[3].range();
    if(!loss.valid()||!refocus.valid()||!centre.valid())return;
    q[0]=fmax(0.,loss.a);
    q[2]=(centre*coeff).a;q[3]=(centre*coeff).b;
    q[4]=refocus.a;q[5]=refocus.b;
    q[6]=outmul(bound.err,coeff.b);
    q[7]=1.;
}

