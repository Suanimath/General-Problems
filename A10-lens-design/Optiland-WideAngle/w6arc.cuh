// Materials are absolute (5/(nd-1), dispersion, partial dispersion, al).
// The common geometry gauge is the d-power/reduced-thickness chart of "real".
// Index 5 is the common E3/E4 curvature and never scaled by substituting E4.
DEV void arcTransport(const Lens&real,const Lens&v,Lens&w){
    w=v;
    for(int j=0;j<5;j++)subst(w,slot(j),material(real,slot(j)));
}
KERNEL void arcBase(const Lens*real,const Lens*base,double*q,double*z,double*diag,
                    double*test,int*bad){
    int b=blockIdx.x;
    const Lens&x=base[b];Lens w;
    for(int j=0;j<8;j++){
        if((j==0||j==2||j==7)&&!waSame(material(*real,j),material(x,j)))bad[b]=1;
        coords(material(x,j),q+b*WAM+6*j);
    }
    arcTransport(*real,x,w);
    encode(w,z+b*NZ);
    // Substitution on encoded variables is diagonal and has no offset.
    double ones[NZ];for(int k=0;k<NZ;k++)ones[k]=1.;
    Lens d=x;chart(d,ones);
    Lens y;arcTransport(*real,d,y);encode(y,diag+b*NZ);
    double old[NZ],v[NZ],mx=0.;encode(x,old);
    for(int k=0;k<NZ;k++){
        double u=diag[b*NZ+k];
        if(!(u>0.&&isfinite(u)))bad[b]=1;
        mx=fmax(mx,fabs(z[b*NZ+k]-u*old[k]));
    }
    chart(w,z+b*NZ);
    for(int j=0;j<5;j++)subst(w,slot(j),material(x,slot(j)));
    encode(w,v);chart(w,v);
    for(int j=0;j<37;j++)mx=fmax(mx,fabs(w.a[j]-x.a[j]));
    test[b]=mx;
}
KERNEL void arcFeature(const Lens*real,const Glass*cat,const int*use,int n,const double*q,
            const double*v,const double*H,const double*T,WAFeat*Y){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=8*n)return;
    int k=i/n,ix=i%n;
    WAFeat&z=Y[i];z.valid=0.;
    if(!use[ix]||k==0||k==2||k==7)return;
    Glass h=cat[ix];
    if(k==3&&waSame(h,material(*real,2)))return;
    coords(h,z.d);
    for(int j=0;j<6;j++)z.d[j]-=q[k*6+j];
    // Domain restriction is defined by the reference point on the
    // straight material chord. It is identical in the paired models.
    Glass origin=raw(q+k*6);
    double cost=0.;
    for(int j=0;j<3;j++)cost+=(sq((origin.n[j]-h.n[j])/.19)+sq((origin.a[j]-h.a[j])/.13))/3.;
    cost+=sq(z.d[1]/.7)+sq(z.d[2]/.7);
    for(int j=0;j<WAM;j++)z.r[j]=waDot(H+j*WAM+6*k,z.d);
    for(int j=0;j<NZ;j++){
        z.dz[j]=waDot(T+j*WAM+6*k,z.d);
        z.net[j]=waNorm(j)*z.dz[j];
    }
    z.linear=waDot(v+6*k,z.d);
    z.quadratic=.5*waDot(z.r+6*k,z.d);
    z.span=cost;z.valid=isfinite(cost+z.linear+z.quadratic);
}
// One actual tuple for each complete path. Zero is reserved for an
// inactive categorical variable, forbidden on every one of these paths.
KERNEL void arcLift(const Lens*real,const Glass*cat,int pitch,const int*slots,const WAFeat*set,
                 const int*map,const double*z,const double*T,const double*v,const double*H,
                 const double*u,const int*path,int N,double price,const double*expected,
                 const double*value,const double*t,double axial,Lens*out,int*tags,double*rec,int*bad){
    int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=N)return;
    double e[WAM]={},shape[NZ],span=0.,extra=0.,step=0.,rawcost=0.,eta=0.,norm=0.;
    int*id=tags+8*b;int moved=0;
    for(int j=0;j<8;j++)id[j]=-1;
    for(int j=0;j<WT;j++){
        int ix=path[b*WT+j],a=slots[j];
        if(ix<=0||ix>=pitch){atomicAdd(bad,1);return;}
        int row=j*pitch+ix;
        id[a]=map[row];
        const WAFeat&f=set[row];
        if(id[a]<0||id[a]>=pitch-1||!f.valid){atomicAdd(bad,1);return;}
        if(!waSame(material(*real,a),cat[id[a]]))moved++;
        for(int h=0;h<6;h++)e[6*a+h]=f.d[h];
        span+=f.span;
    }
    for(int j=0;j<WAM;j++){
        double r=v[j];for(int k=0;k<WAM;k++)r=fma(.5*H[j*WAM+k],e[k],r);
        rawcost=fma(r,e[j],rawcost);
        eta=fma(u[j],e[j],eta);
    }
    for(int j=0;j<NZ;j++){
        double y=0.;for(int k=0;k<WAM;k++)y=fma(T[j*WAM+k],e[k],y);
        shape[j]=z[j]+y;
        step=fmax(step,fabs(y));norm+=sq(waNorm(j)*y);
    }
    double check=fabs(rawcost+price*(span+norm)-expected[b]);
    if(!(check<1.e-10)){atomicAdd(bad,1);return;}
    Lens w=*real;chart(w,shape);
    for(int j=0;j<WT;j++)subst(w,slots[j],cat[id[slots[j]]]);
    double coord[NZ];encode(w,coord);chart(w,coord);
    Lens ref;arcTransport(*real,w,ref);
    encode(ref,coord);
    for(int j=0;j<NZ;j++)extra=fmax(extra,fabs(coord[j]-shape[j]));
    if(!(extra<1.e-9)){atomicAdd(bad,1);return;}
    out[b]=w;
    double *d=rec+12*b;
    d[0]=*t;d[1]=*t+eta;d[2]=*value+rawcost-axial*eta*eta;
    d[3]=*value+expected[b];d[4]=sqrt(span);d[5]=step;d[6]=price;
    d[7]=sqrt(norm);d[8]=moved;d[9]=check;d[10]=extra;d[11]=eta;
}
KERNEL void arcRank(int n,const double*diag,const Quality*q,const Quality*warm,
              int moves,double*rank,int*counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const double *v=diag+12*i;const Quality&y=q[i];const Quality&w=warm[i];
    if(v[8]<moves||!isfinite(v[2]+v[3]))return;
    atomicAdd(counts,1);
    if(y.bad||w.bad||y.walk<=0.||!isfinite(y.v+w.v+y.slack))return;
    atomicAdd(counts+1,1);
    if(y.slack>=-1.e-7)atomicAdd(counts+2,1);
    if(y.slack>=-2.e-2)atomicAdd(counts+3,1);
    if(y.slack>=-.2)atomicAdd(counts+4,1);
    if(y.slack>=-.6)atomicAdd(counts+5,1);
    double deficit=fmax(0.,-y.slack);
    // Only nomination criteria; the final contest score is never penalized.
    rank[i]=y.v+.06*sq(deficit);
    rank[n+i]=w.v+.08*sq(deficit);
    rank[2*n+i]=v[3]+.02*sq(deficit)+.008*w.v;
    rank[3*n+i]=v[3];
}
