// Row order 1,c,F,y,h,z, stored as a packed symmetric matrix. An interval
// projection test works with any directions, including approximate solutions
// of a regularised least squares system.
DX int symindex(int i,int j){int a=min(i,j),b=max(i,j);return b*(b+1)/2+a;}
DX I warp_accum(I x){
    for(int j=16;j>0;j/=2){
        I a(__shfl_down_sync(0xffffffff,x.a,j),__shfl_down_sync(0xffffffff,x.b,j));
        x=x+a;
    }
    return x;
}
struct Equation {
    I q[5],tol;
    DX void set(Row& row,I margin){
        for(int j=0;j<5;j++)q[j]=row.col[j];
        tol=sym(row.err+margin);
    }
    DX bool cut(AxisBox&f){
        for(int j=1;j<5;j++){
            I a=q[j];if(!a.nz())continue;
            I v=q[0];
            for(int k=1;k<5;k++)if(k!=j)v=v+q[k]*f.zone[k-1];
            if(!narrow(f.zone[j-1],(tol-v)/a))return false;
        }
        return true;
    }
};
DX void constraints(Rear&r,AxisBox&f,Equation*e){
    Row row;
    Form c=in1(f),F=in2(f),y=in3(f);
    Form d=inverse(r.l.mD)*(r.l.rD-r.l.qD*c);
    Form s=inverse(r.l.mD)*(r.l.rD+c);
    Form A=inverse(r.l.qD)*(r.l.rD+r.l.invb*F);
    row.assemble(f,-y,A-c-d*y,I(0.));
    e[0].set(row,I(0.));
    Form p=inverse(r.l.m[0])*(r.l.R[0]-r.l.rD-(r.l.m[0]-r.l.mD)*s);
    Form q=inverse(r.l.m[2])*(r.l.R[2]-r.l.rD-(r.l.m[2]-r.l.mD)*s);
    Form value=-(d+p+q)*(A-s)+p*q*(I(1.)-y);
    row.assemble(f,r.l.first-A,value,I(0.));
    I tol=I(.10000000000000002)*r.h*r.E[0]*r.E[2]/r.l.mc;
    e[1].set(row,sym(tol));
}
struct Conic {
    I m[15],limit;
    Equation eq[2];
    DX I entry(int i,int j){return m[symindex(i,j)];}
    __device__ bool project(AxisBox &f){
        if(!(limit.a>=0.&&limit.valid()))return true;
        for(int j=0;j<15;j++)if(!m[j].valid())return true;
        // Five independent rows of a floating preconditioner. The inverse
        // is used to choose directions, never to justify rejection.
        double A[5][5],rhs[5][5],weights[2],diag=1.e-60;
        for(int k=0;k<2;k++){
            double t=fmax(eq[k].tol.b,1.e-24);
            weights[k]=fmin(1.e18,limit.b*limit.b/(t*t));
        }
        for(int j=0;j<5;j++){
            for(int k=0;k<5;k++){
                double u=midx(entry(j,k));
                for(int h=0;h<2;h++)u+=weights[h]*midx(eq[h].q[j])*midx(eq[h].q[k]);
                A[j][k]=u;rhs[j][k]=j==k?1.:0.;
            }
            diag=fmax(diag,A[j][j]);
        }
        for(int j=0;j<5;j++)A[j][j]+=diag*1.e-11+.05*limit.b*limit.b;
        for(int j=0;j<5;j++){
            if(!(A[j][j]>0.)||!isfinite(A[j][j]))return true;
            double s=1./A[j][j];
            for(int k=0;k<5;k++){A[j][k]*=s;rhs[j][k]*=s;}
            for(int k=0;k<5;k++)if(k!=j){
                double z=A[k][j];
                for(int i=0;i<5;i++){A[k][i]-=z*A[j][i];rhs[k][i]-=z*rhs[j][i];}
            }
        }
        // For every direction x, |x'Mv| <= ||x||_M * limit, where M is
        // the unregularised Gram matrix. Add multiples of two optical
        // equations to the left, their absolute error to the right.
        for(int j=0;j<5;j++){
            Equation e;I norm;
            for(int k=0;k<5;k++){
                I b;
                for(int i=0;i<5;i++)b=b+I(rhs[j][i])*entry(i,k);
                e.q[k]=b;norm=norm+I(rhs[j][k])*b;
            }
            if(!norm.valid()||norm.b<0.)continue;
            I t=I(__dsqrt_ru(norm.b))*limit;
            for(int k=0;k<2;k++){
                double s=0.;
                for(int i=0;i<5;i++)s+=midx(eq[k].q[i])*rhs[j][i];
                I z(s*weights[k]);
                for(int i=0;i<5;i++)e.q[i]=e.q[i]+eq[k].q[i]*z;
                t=t+I(hiabs(z))*I(eq[k].tol.b);
            }
            e.tol=sym(t);
            bool ok=e.tol.valid();
            for(int k=0;k<5;k++)ok=ok&&e.q[k].valid();
            if(!ok)continue;
            I z=e.q[0];
            for(int k=1;k<5;k++)z=z+e.q[k]*f.zone[k-1];
            if(!compatible(z,e.tol)||!e.cut(f))return false;
        }
        return true;
    }
};
// Rows represent deviations in scaled BFD, so z enters with coefficient -1.
extern "C" __global__ void conicAxis(const double*table,const double*glass,const int*pairs,int N,
        const double*rad,double*box,int*code,int nr,double*values){
    int j=blockIdx.x,tid=threadIdx.x;
    if(j>=N)return;
    Rear r;double*tab=box+10*j;
    int status=r.init(table,glass,pairs+2*j,tab,false);
    if(!status)status=r.propagate(1);
    if(status){if(!tid)code[j]=status;return;}
    AxisBox f;f.init(r);
    Row row;
    I w;
    if(tid<3*nr){
        AxisRay ray;
        int h=15-((tid%nr)*7)%16;
        int ok=ray.compute(r,f,tid/nr,h,rad);
        if(ok==1){
            row.assemble(f,ray.offset,ray.drift,I(0.));
            row.col[5]=I(-1.);
            if(row.ok()){
                // De-emphasize rows with a very broad optical remainder.
                // All chosen weights are <= their guaranteed physical weight.
                double base=fmax(1.e-25,r.h.b*.08),ratio=hiabs(row.err)/base;
                w=I(fmin(ray.weight.a,ray.weight.a/(1.+ratio*ratio)));
            }
        }else if(ok<0)status=-25;
    }
    if(__syncthreads_count(status<0)){if(!tid)code[j]=-26;return;}
    __shared__ double buf[2][44];
    int index=0;
    for(int k=0;k<6;k++)for(int l=0;l<=k;l++){
        I t=warp_accum(w.a>0.?w*row.col[k]*row.col[l]:I(0.));
        if(!(tid%32))storeI(buf[tid/32]+2*index,t);
        index++;
    }
    I rem=warp_accum(w.a>0.?w*sq(row.err):I(0.));
    if(!(tid%32))storeI(buf[tid/32]+42,rem);
    __syncthreads();
    if(tid<22){
        I t=loadI(buf[0]+2*tid);
        if(blockDim.x==64)t=t+loadI(buf[1]+2*tid);
        storeI(values+44*j+2*tid,t);
    }
    if(!tid)code[j]=0;
}

extern "C" __global__ void conicSolve(const double*table,const double*glass,const int*pairs,int N,
        double*box,int*code,const double*values){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N||code[j])return;
    Rear r;double*tab=box+10*j;
    int status=r.init(table,glass,pairs+2*j,tab,false);
    if(!status)status=r.propagate(1);
    if(status){code[j]=status;return;}
    AxisBox f;f.init(r);
    const double*d=values+44*j;
    I w=loadI(d+40),err=loadI(d+42);
    Conic p;constraints(r,f,p.eq);
    if(!p.eq[0].cut(f)||!p.eq[1].cut(f)){code[j]=20;return;}
    if(w.a>0.&&w.valid()&&err.valid()&&err.b>=0.){
        I q[5];
        for(int k=0;k<5;k++)q[k]=loadI(d+30+2*k);
        for(int k=0;k<5;k++)for(int l=0;l<=k;l++){
            int i=symindex(k,l);
            p.m[i]=loadI(d+2*i)-q[k]*q[l]/w;
        }
        I limit=root(I(.004300650000000001)*I(9.)/I(2500.))*I(r.h.b)+root(I(err.b));
        p.limit=limit;
        if(!p.project(f)){code[j]=21;return;}
        I s=q[0];
        for(int k=1;k<5;k++)s=s+q[k]*f.zone[k-1];
        I z=-s/w+sym(limit/root(w));
        if(z.valid()&&!narrow(r.z,z)){code[j]=22;return;}
    }
    if(!p.eq[0].cut(f)||!p.eq[1].cut(f)||!f.exportTo(r)){code[j]=23;return;}
    status=r.propagate(2);
    if(status){code[j]=status;return;}
    r.write(tab);
}

