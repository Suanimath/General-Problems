// One sensor, arbitrary separation of third and fourth vertices.
// Free parameters are F=1/f, y=-c4*t4 and D=1-c4*BFD.
// U is affine in F,y; all nonlinear bending depends on h = squared
// angular momentum about the last center times the squared curvature.
// Each expansion encloses its own remainder before any optical selection.
struct Lin {
    I a,b,c;
    __device__ Lin(){}
    __device__ Lin(I x,I y,I z):a(x),b(y),c(z){}
    DX I step(I x,I y){return b*x+c*y;}
};
DX Lin operator+(Lin x,Lin y){return Lin(x.a+y.a,x.b+y.b,x.c+y.c);}
DX Lin operator-(Lin x,Lin y){return Lin(x.a-y.a,x.b-y.b,x.c-y.c);}
DX Lin operator*(I q,Lin x){return Lin(q*x.a,q*x.b,q*x.c);}
struct Model {
    Lin l;
    I rem;
    DX I delta(I x,I y){return l.step(x,y)+rem;}
    DX I full(I x,I y){return l.a+delta(x,y);}
};
struct Coeff {I a,b,c,d,err;};
struct Frame {
    Lin x;
    I f0,y0,t,u,d0,d;
    DX void init(Exit& e,I F,I Y,I D){
        f0=I(midx(F));y0=I(midx(Y));d0=I(midx(D));
        t=F-f0;u=Y-y0;d=D-d0;
        x=Lin(e.alpha(f0)+e.beta*y0,inverse(e.den),e.beta);
    }
    DX Lin angular(I p,I wY){
        return Lin((I(1.)-y0)*p-x.a*wY,-x.b*wY,-p-x.c*wY);
    }
};
struct InputRay {
    I p,q,w,A,B,L;
    __device__ bool trace(Exit& e,int k,I X,I Y,I sa,I ca){
        I l(0.),u=sa,v=ca;
        L=X*sa;
        for(int j=0;j<3;j++){
            I eta=j==0?inverse(I(e.L.n[k])):j==1?I(e.L.n[k]):inverse(I(e.L.m[k]));
            I c=e.L.c[j],B0=v-c*(X*l+Y*u),rho=sq(X)+sq(Y);
            I disc=sq(B0)-sq(c)*rho;
            if(!(disc.a>0.&&B0.a>0.))return false;
            I inc=root(disc),jump=c*rho/(B0+inc);
            I x=X+l*jump,y=Y+u*jump,h=v*jump;
            I tr=I(1.)-sq(eta)*(I(1.)-disc);
            if(!(tr.a>0.))return false;
            I K=root(tr)-eta*inc;
            l=eta*l-K*c*x;u=eta*u-K*c*y;v=eta*v+K*(I(1.)-c*h);
            if(!(v.a>0.&&(I(1.)-c*h).a>0.))return false;
            if(j<2){
                I gap=(e.L.t[j]-h)/v;
                X=x+gap*l;Y=y+gap*u;
            }else{
                I n(e.L.m[k]);
                p=n*l;q=n*u;w=n*v;
                A=n*(v*x-h*l);B=n*(v*y-h*u);
            }
        }
        return true;
    }
};
struct Secant {
    I h,m2,C,S,S1,S2;
    DX void at(I m,I norm){
        h=norm;m2=sq(m);
        I a=m2-h,b=I(1.)-h;
        I g=root(a),d=root(b);
        C=(g*d+h)/m2;
        S=(m2-I(1.))/(m2*(g+d));
        I t=inverse(I(2.)*g*d);
        S1=S*t;S2=S1*(t+I(.5)*(inverse(a)+inverse(b)));
    }
};
struct Angular {
    Secant z,r;
    I f,y,quadratic,dh;
    DX int setup(Frame&g,Lin X,Lin Y,Lin Z,I m){
        I h=sq(X.a)+sq(Y.a)+sq(Z.a);
        f=I(2.)*(X.a*X.b+Y.a*Y.b+Z.a*Z.b);
        y=I(2.)*(X.a*X.c+Y.a*Y.c+Z.a*Z.c);
        I dx=X.step(g.t,g.u),dy=Y.step(g.t,g.u),dz=Z.step(g.t,g.u);
        quadratic=sq(dx)+sq(dy)+sq(dz);
        dh=f*g.t+y*g.u+quadratic;
        I H=meet(h+dh,sq(X.a+dx)+sq(Y.a+dy)+sq(Z.a+dz));
        if(!H.valid())return -21;
        if(H.a>1.)return 21;
        if(!(H.b<1.&&h.b<1.))return 0;
        z.at(m,h);r.at(m,H);
        return 1;
    }
    DX Model out(Frame&g,I p,Lin J){
        Model v;
        I dJ=J.step(g.t,g.u);
        I Z=z.S1*(J.a-z.m2*z.S*p);
        v.l=Lin(z.C*p+z.S*J.a,Z*f+z.S*J.b,Z*y+z.S*J.c);
        I H2=r.S2*(J.a+dJ-r.m2*r.S*p)-r.m2*sq(r.S1)*p;
        v.rem=Z*quadratic+z.S1*dJ*dh+I(.5)*H2*sq(dh);
        return v;
    }
};
DX Model divide_model(Model n,Model w,Frame&g,I W){
    Model out;
    I a=n.l.a/w.l.a;
    out.l=Lin(a,(n.l.b-a*w.l.b)/w.l.a,(n.l.c-a*w.l.c)/w.l.a);
    out.rem=(n.rem-a*w.rem-out.l.step(g.t,g.u)*w.delta(g.t,g.u))/W;
    return out;
}
DX void terms(Coeff&z,Frame&g,Model P,Lin U,Model w,I W,I Vf,I Vy){
    Model a;
    a.l=g.d0*P.l-U;a.rem=g.d0*P.rem;
    Model r=divide_model(a,w,g,W),v=divide_model(P,w,g,W);
    z.a=r.l.a;z.b=r.l.b;z.c=r.l.c;z.d=v.l.a;
    z.err=r.rem+g.d*(v.rem+(v.l.b-Vf)*g.t+(v.l.c-Vy)*g.u);
}
DX void center_model(Coeff&r,I ref0,I refF,I refY,I refD){
    r.a=r.a-ref0;r.b=r.b-refF;r.c=r.c-refY;r.d=r.d-refD;
}
struct Mom {
    // upper triangle of [value, F, y, D], linear sums x,y, weight, squared residual
    I v[20];
    DX void add(I w,Coeff z,int base){
        v[0]=v[0]+w*sq(z.a);v[1]=v[1]+w*z.a*z.b;v[2]=v[2]+w*z.a*z.c;v[3]=v[3]+w*z.a*z.d;
        v[4]=v[4]+w*sq(z.b);v[5]=v[5]+w*z.b*z.c;v[6]=v[6]+w*z.b*z.d;
        v[7]=v[7]+w*sq(z.c);v[8]=v[8]+w*z.c*z.d;v[9]=v[9]+w*sq(z.d);
        v[base]=v[base]+w*z.a;v[base+1]=v[base+1]+w*z.b;
        v[base+2]=v[base+2]+w*z.c;v[base+3]=v[base+3]+w*z.d;
        v[19]=v[19]+w*sq(z.err);
    }
};
struct FieldRef {
    I Vf,Vy,r0,r1,r2,r3;
    __device__ void init(Exit&e,Frame& g,int field,const double*ang){
        if(!field)return;
        Sight s;I hit;
        if(!e.line(1,I(0.),loadI(ang),loadI(ang+2),s,hit))return;
        Lin u=g.angular(s.p,s.b);
        Bend z;
        if(!z.last(s,e.m,u.a)||!z.W.nz())return;
        I r=z.P/z.W;
        I v=z.derivative(e.m,u.a)/sq(z.W)/z.W;
        I a=(g.d0*z.P-u.a)/z.W;
        I h=g.d0*v-(I(1.)+u.a*r*z.derivative(e.m,u.a)/z.W)/z.W;
        // These six numbers are constant across rays and colours, hence
        // disappear upon centering. Their rounding is immaterial.
        Vf=I(midx(v*u.b));Vy=I(midx(v*u.c));
        r0=I(midx(a));r1=I(midx(h*u.b));r2=I(midx(h*u.c));r3=I(midx(r));
    }
};
__device__ int optical(Exit&e,Frame& g,InputRay& ray,FieldRef& ref,int k,int field,I weight,Mom&out){
    Lin U=g.angular(ray.p,ray.A),V=g.angular(ray.q,ray.B),Z=(-ray.L)*g.x;
    Angular a;
    int code=a.setup(g,U,V,Z,I(e.L.m[k]));
    if(code!=1)return code;
    Model W=a.out(g,ray.w,(-ray.p)*U-ray.q*V);
    I w=W.full(g.t,g.u);
    if(w.b<=0.)return 22;
    if(!(w.a>0.&&W.l.a.a>0.))return 0;
    Coeff z;
    Model P=a.out(g,ray.p,ray.w*U+ray.q*Z);
    terms(z,g,P,U,W,w,I(0.),I(0.));
    out.add(weight,z,10);
    if(field){
        Model R=a.out(g,ray.q,ray.w*V-ray.p*Z);
        terms(z,g,R,V,W,w,ref.Vf,ref.Vy);
        center_model(z,ref.r0,ref.r1,ref.r2,ref.r3);
        out.add(weight,z,14);
    }
    out.v[18]=out.v[18]+weight;
    return 1;
}


// A block accumulates one field at a time. Omitting a ray whose interval
// crosses a singularity only weakens a bound. A strictly impossible required
// ray rejects the whole box. The axial field uses 16 annular bounds.
DX I warp_sum(I x){
    for(int k=16;k>0;k/=2){
        I y(__shfl_down_sync(0xffffffff,x.a,k),__shfl_down_sync(0xffffffff,x.b,k));
        x=x+y;
    }
    return x;
}
extern "C" __global__ void sensors(const double*shape,const double*glass,const int*pairs,int N,
        const double*ang,const double*rad,const double*box,const double*nodes,int nr,int fields,
        double*data,int*status){
    int idx=blockIdx.x/fields;
    if(idx>=N)return;
    int j=blockIdx.x%fields;
    int field=(j==0?0:(j==1?2:1));
    int tid=threadIdx.x;
    int count=field?nr:16;
    Exit ex;
    int bad=ex.setup(shape,glass,pairs+2*idx);
    const double *tab=box+6*idx;
    Frame f;
    f.init(ex,loadI(tab),loadI(tab+2),loadI(tab+4));
    FieldRef ref;
    ref.init(ex,f,field,ang+4*field);
    Mom m;
    I sa=loadI(ang+4*field),ca=loadI(ang+4*field+2);
    for(int k=tid;k<3*count;k+=blockDim.x){
        int wave=k/count,r=k%count;
        InputRay ray;
        I X,Y,w;
        if(field){
            X=I(6.25)*I(nodes[3*r]);Y=I(6.25)*I(nodes[3*r+1]);w=I(nodes[3*r+2]);
        }else{
            X=loadI(rad+3*r);Y=I(0.);w=I(rad[3*r+2]);
        }
        if(!ray.trace(ex,wave,X,Y,sa,ca)){bad=-22;continue;}
        int ok=optical(ex,f,ray,ref,wave,field,w,m);
        if(ok!=1&&ok!=0)bad=ok;
    }
    __shared__ double mem[8][40];
    int lane=tid%32,warp=tid/32,nwarps=blockDim.x/32;
    int stopped=__syncthreads_count(bad<0);
    int reject=__syncthreads_count(bad>0);
    if(stopped||reject){
        if(!tid)status[blockIdx.x]=stopped?-1:1;
        return;
    }
    for(int k=0;k<20;k++){
        I v=warp_sum(m.v[k]);
        if(!lane)storeI(mem[warp]+2*k,v);
    }
    __syncthreads();
    if(tid<20){
        I a=loadI(mem[0]+2*tid);
        for(int i=1;i<nwarps;i++)a=a+loadI(mem[i]+2*tid);
        storeI(mem[0]+2*tid,a);
    }
    __syncthreads();
    if(tid<11){
        I x=I(0.),w=loadI(mem[0]+36);
        if(tid==10)x=loadI(mem[0]+38);
        else if(w.a>0.){
            x=loadI(mem[0]+2*tid);
            if(field){
                int i=tid<4?0:tid<7?1:tid<9?2:3;
                int k=tid-(i==0?0:i==1?3:i==2?5:6);
                I u=loadI(mem[0]+20+2*i),v=loadI(mem[0]+20+2*k);
                I a=loadI(mem[0]+28+2*i),b=loadI(mem[0]+28+2*k);
                x=x-(u*v+a*b)/w;
            }
        }
        storeI(data+blockIdx.x*22+2*tid,x);
    }
    if(!tid)status[blockIdx.x]=0;
}
extern "C" __global__ void ellipse(const double *shape,const double*glass,const int*pairs,int N,
        double*box,int fields,const double*data,const int*status,int*code,double*report){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int rejected=0;
    for(int j=0;j<fields;j++){
        int f=status[fields*i+j];
        if(f<0){code[i]=-21;return;}
        rejected+=f;
    }
    if(rejected){code[i]=21;return;}
    Exit ex;int e=ex.setup(shape,glass,pairs+2*i);
    if(e){code[i]=e;return;}
    I m[11];
    for(int j=0;j<fields;j++){
        const double*t=data+22*(fields*i+j);
        for(int k=0;k<11;k++)m[k]=m[k]+loadI(t+2*k);
    }
    double*tab=box+6*i;
    code[i]=0;
    for(int j=0;j<11;j++)if(!m[j].valid()){code[i]=-26;return;}
    if(!(m[9].a>0.))return;
    I F=loadI(tab),y=loadI(tab+2),D=loadI(tab+4);
    I x=ex.alpha(F)+ex.beta*y;
    Frame f;f.init(ex,F,y,D);
    I g=m[9],a=m[3],b=m[6],c=m[8];
    Merit2 q;
    q.err=m[10].b;
    q.m[0]=m[0]-sq(a)/g;q.m[1]=m[1]-a*b/g;q.m[2]=m[2]-a*c/g;
    q.m[3]=m[4]-sq(b)/g;q.m[4]=m[5]-b*c/g;q.m[5]=m[7]-sq(c)/g;
    I budget=I(x.maxsq())*I(.004300650000000001)*I(9.)/I(2500.);
    I lower;
    bool keep=q.reduce(f.t,f.u,budget,lower);
    double bound=0.;
    if(lower.a>0.&&x.maxsq()>0.){
        double value=__dsub_rd(__dsqrt_rd(lower.a),__dsqrt_ru(q.err));
        if(value>0.)bound=__ddiv_rd(__dmul_rd(2500.,__dmul_rd(value,value)),__dmul_ru(9.,x.maxsq()));
    }
    report[2*i]=bound;report[2*i+1]=q.err;
    if(!keep){code[i]=22;return;}
    F=meet(F,f.f0+f.t);y=meet(y,f.y0+f.u);
    if(empty(F)||empty(y)){code[i]=23;return;}
    I lim=(root(budget)+root(I(q.err)))/root(g);
    I z=f.d0-(a+b*f.t+c*f.u)/g;
    if(z.valid()&&lim.valid())D=meet(D,z+hull0(lim.b));
    if(empty(D)){code[i]=24;return;}
    e=ex.shrink(F,y,2);
    if(e){code[i]=e;return;}
    storeI(tab,F);storeI(tab+2,y);storeI(tab+4,D);
}

