// Read one field of folded pairs. For non-axial fields remove one common
// y centroid; x differences on mirror pairs already remove the x centroid.
extern "C" __global__ void screen5(const double*tab,const double*boxes,int N,int*code,
    const double*def,const double*rays,int nr,double*values,double relax,int fullweight){
    int j=blockIdx.x,tid=threadIdx.x;
    if(j>=N||code[j])return;
    Gap r;r.init(boxes+12*j,tab);r.modes();
    AxisBox f;f.init(r);
    I ds=loadI(def+2*j)*(r.x+r.v);
    if(!ds.valid())return;
    double base=fmax(1.e-24,hiabs(r.x*r.ib)*relax);
    I sums[29];
    int invalid=0;
    for(int i=tid;i<nr;i+=blockDim.x){
        const double* ray=rays+17*i;
        GField g;
        int ok=g.through3(r,f,ray,int(ray[14]));
        if(ok==1)ok=g.through4(r,ds);
        if(ok!=1){
            if(ok<0)invalid=-1;
            if(ok==2&&invalid>=0)invalid=1;
            continue;
        }
        double p=ray[15];
        double err=fmax(ray[16]?hiabs(g.row[0].err):0.,hiabs(g.row[1].err));
        double ratio=err/base;
        I w(fullweight?p:fmin(p,p/(1.+ratio*ratio)));
        if(!(w.a>0.))continue;
        sums[28]=sums[28]+w;
        for(int h=ray[16]?0:1;h<2;h++){
            Row z=g.row[h];
            sums[21]=sums[21]+w*sq(z.err);
            for(int k=0;k<6;k++){
                I b=w*z.col[k];
                if(h)sums[22+k]=sums[22+k]+b;
                for(int l=0;l<=k;l++){
                    int n=symindex(k,l);
                    sums[n]=sums[n]+b*z.col[l];
                }
            }
        }
    }
    __shared__ double buf[4][58];
    int bad=__syncthreads_count(invalid<0),reject=__syncthreads_count(invalid>0);
    if(bad||reject){if(!tid)code[j]=bad?-40:40;return;}
    int lane=tid%32,warp=tid/32;
    for(int i=0;i<29;i++){
        I k=warp_accum(sums[i]);if(!lane)storeI(buf[warp]+2*i,k);
    }
    __syncthreads();
    if(tid<29){
        I v=loadI(buf[0]+2*tid);
        for(int k=1;k<blockDim.x/32;k++)v=v+loadI(buf[k]+2*tid);
        storeI(buf[0]+2*tid,v);
    }
    __syncthreads();
    if(tid<22){
        I w=loadI(buf[0]+56);
        if(!(w.a>0.))return;
        I v=loadI(buf[0]+2*tid);
        if(tid<21){
            int k=0;
            while((k+1)*(k+2)/2<=tid)k++;
            int l=tid-k*(k+1)/2;
            v=v-loadI(buf[0]+44+2*k)*loadI(buf[0]+44+2*l)/w;
        }
        double* dest=values+44*j+2*tid;
        storeI(dest,v+loadI(dest));
    }
}
DX void pack5(J4 value,I margin,Equation& e){
    e.q[0]=value.a;
    for(int i=0;i<4;i++)e.q[i+1]=value.b[i];
    e.tol=sym(margin+value.e);
}
__device__ __noinline__ bool extra5(AxisBox& f,Gap&r,Equation*eq){
    J4 gap=f.variable(0),c=f.variable(1),F=f.variable(2),v=f.variable(3);
    J4 d=inverse(r.m)*(r.u-r.q*c),g=inverse(r.m)*(r.u+c);
    J4 Ac=inverse(r.q)*(r.u+F),lam=Ac-g,a=Ac-c,x=a-d*v;
    J4 dev[2],b[2];
    for(int j=0;j<2;j++){
        int k=2*j;I m=r.at(9+k),dm=m-r.m;
        I left=r.at(3+k)/r.u;
        b[j]=left+gap*(r.at(k)/r.H-left);
        if(b[j].range().a<=0.)return false;
        J4 dr=(r.at(3+k)-r.u*r.at(k)/r.H)*gap/b[j];
        dev[j]=inverse(m)*(dr-dm*g);
    }
    J4 first=((r.at(3)*r.at(2)-r.at(5)*r.at(0))/(r.H*r.mc))*gap/b[0]/b[1];
    J4 coef=(dev[0]+dev[1])*lam-dev[0]*dev[1]*(one()-v);
    pack5(a*(first-Ac)-v*((first-g)*d+coef),r.x*r.tau,eq[0]);
    // z is not another variable in this Taylor model. Retain its actual
    // interval in the geometric identity.
    I t=I(midx(r.z));
    pack5((one()-t)*x-t*v,sym((r.z-t)*(r.x+r.v)),eq[1]);
    return true;
}
extern "C" __global__ void solve5(const double*tab,double*boxes,int N,int*code,const double*def,
          const double*values,double*diagnostic,double ceiling){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N||code[j])return;
    Gap r;double* row=boxes+12*j;
    r.init(row,tab);r.modes();
    AxisBox f;f.init(r);
    const double*d=values+44*j;
    I w=loadI(d+40),err=loadI(d+42);
    Conic p;
    if(!extra5(f,r,p.eq))return;
    if(!p.eq[0].cut(f)||!p.eq[1].cut(f)){code[j]=41;return;}
    if(w.a>0.&&w.valid()&&err.valid()&&err.b>=0.){
        I q[5];
        for(int k=0;k<5;k++)q[k]=loadI(d+30+2*k);
        for(int k=0;k<5;k++)for(int l=0;l<=k;l++){
            int i=symindex(k,l);
            p.m[i]=loadI(d+2*i)-q[k]*q[l]/w;
        }
        I scale=meet(r.x*r.ib,r.v*r.z*r.ib/(one()-r.z));
        if(empty(scale)){code[j]=-41;return;}
        I limit=root(I(ceiling)*I(9.)/I(2500.))*I(hiabs(scale))+root(I(err.b));
        p.limit=limit;
        if(diagnostic){storeI(diagnostic+4*j,p.m[0]);storeI(diagnostic+4*j+2,limit);}
        if(!p.project(f)){code[j]=42;return;}
        I s=q[0];
        for(int k=1;k<5;k++)s=s+q[k]*f.zone[k-1];
        I ds=loadI(def+2*j)*(r.x+r.v);
        I off=I(midx(ds))-s/w+sym(p.limit/root(w));
        if(ds.valid()&&off.valid()&&!compatible(off,ds)){code[j]=43;return;}
    }
    if(!p.eq[0].cut(f)||!p.eq[1].cut(f)||!f.save(r)){code[j]=44;return;}
    int a=r.para(2);
    if(a){code[j]=a;return;}
    r.write(row);
}
