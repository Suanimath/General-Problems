// The finite-field form h(X-s/F), with s the incident transverse momentum.
// z=h(B-B_gauss) remains the last column. subtracting s/F is common to
// all rays in a field. Linearize only the small non-Gaussian differences.
struct Incident {
    I p[2],A[2],s[2],L,w;
    __device__ bool init(const double*prefix,const double*glass,int id,int k,const double*node,const double*ang){
        I X=I(6.25)*I(node[0]),Y=I(6.25)*I(node[1]),l(0.),a=loadI(ang),v=loadI(ang+2);
        I n(glass[3*id+k]);
        L=X*a;s[1]=a;
        for(int j=0;j<2;j++){
            I c=loadI(prefix+2*j),d=loadI(prefix+4+2*j);
            I eta=j?n:inverse(n);
            I B=v-c*(X*l+Y*a),rho=sq(X)+sq(Y),D=sq(B)-sq(c)*rho;
            if(!(B.a>0.&&D.a>0.))return false;
            I i=root(D),tau=c*rho/(B+i);
            I x=X+tau*l,y=Y+tau*a,h=tau*v;
            I T=I(1.)-sq(eta)*(I(1.)-D);
            if(!(T.a>0.))return false;
            I K=root(T)-eta*i;
            l=eta*l-K*c*x;a=eta*a-K*c*y;v=eta*v+K*(I(1.)-c*h);
            if(!(v.a>0.))return false;
            I dt=(d-h)/v;
            X=x+dt*l;Y=y+dt*a;
        }
        p[0]=l;p[1]=a;w=v;A[0]=v*X;A[1]=v*Y;
        return true;
    }
};
struct Entrance {
    Form B[2],P[2],e[2],w;
    __device__ __noinline__ int refract(Incident&v,I m,I q,Form c){
        I a=v.p[0],b=v.p[1],l=v.A[0],k=v.A[1],t=v.w;
        Form U=a+l*c,V=b+k*c;
        Form H=squareF(U)+squareF(V)+sq(v.L)*squareF(c);
        if(H.range().a>1.)return 2;
        if(!(H.range().b<1.))return 0;
        Form j=rootF(I(1.)-H),gamma=rootF(sq(m)-H);
        Form K=gamma-j;
        // At c=0 the incident plane is regular and no inverse curvature enters.
        Form den=I(1.)-a*U-b*V+t*j;
        if(!(den.range().a>0.))return 0;
        Form z=(sq(l)+sq(k))*c/den;
        for(int i=0;i<2;i++){
            e[i]=K*(inverse(t)*(v.A[i]+v.p[i]*z))-q*v.A[i];
            B[i]=m*v.A[i]+e[i];
            P[i]=v.p[i]-c*(q*v.A[i]+e[i]);
        }
        // z=c |A|^2/den is the sag at the third refracting interface.
        w=t+K*(I(1.)-c*z);
        if(w.range().a<=0.)return 0;
        return 1;
    }
};
struct ExitMap {
    Form T0,T1,U[2],V[2],Pi[2],W;
    __device__ __noinline__ int refract(Incident&v,Entrance&l,I m,I q,Form x,Form y){
        Form dot;
        for(int i=0;i<2;i++)dot=dot+l.P[i]*U[i];
        Form H=squareF(U[0])+squareF(U[1])+sq(v.L)*squareF(x);
        if(H.range().a>1.)return 2;
        if(!(H.range().b<1.))return 0;
        Form gamma=rootF(sq(m)-H),delta=rootF(I(1.)-H);
        Form den=sq(m)-dot+l.w*gamma;
        if(den.range().a<=0.)return 0;
        Form K=gamma-delta;
        Form c=K/l.w;
        T0=q/m-c;T1=c/den;
        for(int i=0;i<2;i++)V[i]=l.P[i]-U[i];
        Form h2=squareF(V[0])+squareF(V[1]);
        Form fac=T1*h2;
        for(int i=0;i<2;i++)Pi[i]=U[i]+(inverse(m)+T0)*V[i]+fac*l.P[i];
        Form cos=l.w-K*(I(1.)-h2/den);
        I co=cos.range();
        if(co.b<=0.)return 2;
        Form b=I(1.)-squareF(Pi[0])-squareF(Pi[1]);
        if(b.range().a>0.){
            W=rootF(b);
            if(hiabs(cos.delta())<hiabs(W.delta())&&co.a>0.)W=cos;
        }else if(co.a>0.)W=cos;
        else return 0;
        if(!(W.range().a>0.))return 0;
        return 1;
    }
};
struct SkewRay {
    Row row[2];
    __device__ __noinline__ bool make(AxisBox&f,Row&out,Form a,Form b,Form d){
        Form J=f.mid[3]*a+b+f.mid[4]*d;
        out.col[0]=f.mid[3]*a.a+b.a;
        out.col[1]=J.b;out.col[2]=J.c;out.col[3]=J.d;
        out.col[4]=a.a*f.half[3];out.col[5]=d.a;
        out.err=J.e+magbox(f.half[3].b)*a.delta()+magbox(f.half[4].b)*d.delta();
        return out.ok();
    }
    __device__ __noinline__ int compute(Rear&r,AxisBox&f,int k,Incident&v){
        I m=r.l.m[k],q=r.l.q[k],R=r.l.R[k],b=r.l.b[k];
        Form c=in1(f),F=in2(f),y=in3(f);
        Entrance l;
        int ok=l.refract(v,m,q,c);
        if(ok!=1)return ok;
        Form g=inverse(m)*(R+c),gd=inverse(r.l.mD)*(r.l.rD+c);
        Form alpha=inverse(r.l.qD)*(r.l.rD+r.l.invb*F);
        Form E0=r.l.invb*F;
        Form d=gd-c;
        Form x=alpha-c-d*y;
        I dm=m-r.l.mD,dr=R-r.l.rD;
        Form dev=k==1?Form(I(0.)):inverse(m)*(dr-dm*gd);
        Form dE=k==1?Form(I(0.)):dm*alpha-dr+q*dev*y;
        Form E=E0+dE;
        if(E.range().a<=0.)return 0;
        Form R0[2];
        ExitMap o;
        for(int i=0;i<2;i++){
            R0[i]=(v.p[i]-R*v.A[i])-g*l.e[i];
            o.U[i]=l.P[i]-(alpha-c)*l.B[i]-y*(R0[i]+dev*l.B[i]);
        }
        ok=o.refract(v,l,m,q,x,y);
        if(ok!=1)return ok;
        if(!r.z.valid())return 0;
        Form coef=I(1.)+(alpha-c+dev*y)/E;
        Form Z,V,S;
        if(k!=1){
            Form D=E*E0;
            Form T=b*E*F;
            if(D.range().a<=0.||T.range().a<=0.)return 0;
            Z=(dr-dm*alpha)/D;
            V=-dm*inverse(m)*(R-q*c)*(alpha-gd)/D;
            S=((I(1.)-b*r.l.invb)*F-b*dE)/T;
        }
        Form t1=o.T1*(o.V[0]*l.B[0]+o.V[1]*l.B[1]);
        Form t2=o.T1*(o.V[0]*l.P[0]+o.V[1]*l.P[1]);
        Form Xc=S+(I(1.)-o.W)/F;
        if(!F.range().nz())return 0;
        for(int i=0;i<2;i++){
            Form TB=o.T0*l.B[i]+t1*l.P[i];
            Form TP=(o.T0+t2)*l.P[i];
            Form a=(R0[i]-v.s[i]/b)/E+v.s[i]*Xc+coef*TB-Z*o.Pi[i];
            Form drift=coef*TP-V*o.Pi[i];
            if(!make(f,row[i],a/o.W,drift/o.W,o.Pi[i]/o.W))return -3;
        }
        return 1;
    }
};

extern "C" __global__ void conicSkew(const double*table,const double*glass,const int*pairs,int N,
        const double*prefix,const double*ang,const double*nodes,int nr,const double*box,
        int*code,double*values,double relax){
    int j=blockIdx.x,tid=threadIdx.x;
    if(j>=N||code[j])return;
    Rear r;const double*t=box+10*j;
    int a=r.init(table,glass,pairs+2*j,t,false);
    if(!a)a=r.propagate(1);
    if(a){if(!tid)code[j]=a;return;}
    AxisBox f;f.init(r);
    I sums[35];
    int invalid=0;
    for(int i=tid;i<3*nr;i+=blockDim.x){
        const double*node=nodes+3*(i%nr);
        int k=i/nr;Incident v;SkewRay ray;
        if(!v.init(prefix,glass,pairs[2*j],k,node,ang)){invalid=-27;continue;}
        int ok=ray.compute(r,f,k,v);
        if(ok!=1){
            if(ok<0)invalid=-28;
            if(ok==2&&invalid>=0)invalid=28;
            continue;
        }
        double p=node[2];
        double base=fmax(1.e-23,r.h.b*relax);
        double err=fmax(hiabs(ray.row[0].err),hiabs(ray.row[1].err));
        double ratio=err/base;
        I w(fmin(p,p/(1.+ratio*ratio)));
        if(!(w.a>0.))continue;
        sums[34]=sums[34]+w;
        for(int h=0;h<2;h++){
            Row z=ray.row[h];
            sums[21]=sums[21]+w*sq(z.err);
            for(int k=0;k<6;k++){
                I b=w*z.col[k];
                sums[22+6*h+k]=sums[22+6*h+k]+b;
                for(int l=0;l<=k;l++){
                    int n=symindex(k,l);
                    sums[n]=sums[n]+b*z.col[l];
                }
            }
        }
    }
    __shared__ double buf[8][70];
    int bad=__syncthreads_count(invalid<0);
    int reject=__syncthreads_count(invalid>0);
    if(bad||reject){if(!tid)code[j]=bad?-29:29;return;}
    int lane=tid%32,warp=tid/32;
    for(int i=0;i<35;i++){
        I k=warp_accum(sums[i]);
        if(!lane)storeI(buf[warp]+2*i,k);
    }
    __syncthreads();
    if(tid<35){
        I v=loadI(buf[0]+2*tid);
        for(int k=1;k<blockDim.x/32;k++)v=v+loadI(buf[k]+2*tid);
        storeI(buf[0]+2*tid,v);
    }
    __syncthreads();
    if(tid<22){
        I w=loadI(buf[0]+68);
        if(!(w.a>0.))return;
        I v=loadI(buf[0]+2*tid);
        if(tid<21){
            int k=0;
            while((k+1)*(k+2)/2<=tid)k++;
            int l=tid-k*(k+1)/2;
            I s;
            for(int h=0;h<2;h++){
                s=s+loadI(buf[0]+44+12*h+2*k)*loadI(buf[0]+44+12*h+2*l);
            }
            v=v-s/w;
        }
        double* dest=values+44*j+2*tid;
        storeI(dest,v+loadI(dest));
    }
}

