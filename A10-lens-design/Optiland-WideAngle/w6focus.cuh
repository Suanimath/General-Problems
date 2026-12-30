// Apply the focal doublet inversion to any two air-spaced elements behind
// the actual stop. The second arm corrects the chromatic suffix exactly.
struct WFCtx {
    double a[3],b[3],vd,extra,raw[8];
    O6Suffix tail;
    DEV WHMap section(const Lens&l,int w,int first,int last)const{
        WHMap m={1.,0.,0.,1.};
        for(int i=first;i<=last;i++){
            double n=dindex(l,i,w);
            m.put(ef*l.a[i]*(n-1.)*((i&1)?-1.:1.),i==last?0.:l.a[16+i]/(ef*((i&1)?1.:n)));
        }
        return m;
    }
    DEV void build(const Lens&l,const WHSeed&r,int j){
        double B0=r.map[1].a+l.a[31]/ef;
        double offset[3];
        for(int w=0;w<3;w++){
            WHMap s=section(l,w,j+4,15);
            s.put(0.,B0);
            offset[w]=j==12?0.:s.b/s.a;
        }
        extra=offset[1];
        vd=j==12?r.map[1].a:0.;
        for(int u=0;u<4;u++)raw[u]=l.a[j+u]*ef;
        for(int u=0;u<4;u++)raw[u+4]=l.a[16+j+u]/ef;
        raw[7]+=vd+extra;
        for(int w=0;w<3;w++){
            WHMap s=section(l,w,j,j+3);
            s.put(0.,raw[7]);a[w]=s.a;b[w]=s.b;
            tail.set(w,offset[w]-extra,s.c,s.d);
        }
    }
};
KERNEL void wfPrepare(const Lens*src,const WHSeed*r,WFCtx*ctx,double*check,int*bad){
 int k=threadIdx.x;if(k>=3)return;
 int j=8+2*k;
 WFCtx c;
 c.build(*src,*r,j);
 double g[6];
 for(int i=0;i<6;i++)g[i]=src->n[3*(j>>1)+i];
 DRInterp I;I.init(g+3);
 DRFrame z;z.make(I,g,c.a,c.b,c.raw[0],c.raw[4]);
 double h[8];z.eval(h);
 double d=0.;
 for(int i=0;i<8;++i)d=fmax(d,fabs(h[i]-c.raw[i]));
 double zero=c.tail.compute(c.a,c.b,g,2,c.raw,1.,nullptr);
 double e=c.tail.compute(c.a,c.b,g,2,h,1.,nullptr);
 if(!(zero<1.e-10&&d<1.e-5&&e<1.e-7))atomicAdd(bad,1);
 double *o=check+8*k;
 o[0]=d;o[1]=zero;o[2]=e;o[3]=c.raw[7];o[4]=c.extra;
 o[5]=c.tail.shear[0];o[6]=c.tail.shear[2];o[7]=c.vd;
 ctx[k]=c;
}
struct WFProbe {
    double g[6];DHGeometry inv;
    HDEV int roots(const Lens&l,int j,const WFCtx&c,const Glass&t,const Glass&u,int family,double scale){
        for(int i=0;i<3;i++){
            inv.alpha[i]=c.a[i];inv.beta[i]=c.b[i];
            g[i]=t.n[i];g[3+i]=u.n[i];
        }
        inv.I.init(g+3);
        inv.X=c.raw[0]*(family==3?(dindex(l,j,1)-1.)/(t.n[1]-1.):1.);
        inv.T=c.raw[4];inv.gap=c.raw[5]*scale;
        if(family==2){
            inv.xs[0]=inv.X;inv.ts[0]=inv.T;return 1;
        }
        return inv.fixedGap(g,family==1,ef);
    }
    DEV void recover(const WFCtx&c,int k,double*h){
        DRFrame z;z.make(inv.I,g,c.a,c.b,inv.xs[k],inv.ts[k]);z.eval(h);
    }
};
DEV bool wfAdmit(const WFCtx&c,const double*h){
    double post=h[7]-c.extra-c.vd;
    if(!(h[4]*ef>1.15&&h[4]<1.1&&h[6]*ef>1.15&&h[6]<1.1&&h[5]*ef>.000003&&h[5]<1.2&&post>0.&&post<1.6))return false;
    for(int i=0;i<4;i++)if(!(fabs(h[i])<6.5))return false;
    return true;
}
DEV void wfFill(Lens&v,int j,const WFCtx&c,const double*h,const Glass&x,const Glass&y){
    for(int i=0;i<3;i++){
        v.n[3*(j/2)+i]=x.n[i];v.n[3*(j/2+1)+i]=y.n[i];
        v.al[3*(j/2)+i]=x.a[i];v.al[3*(j/2+1)+i]=y.a[i];
    }
    for(int i=0;i<4;i++){v.a[j+i]=h[i]/ef;v.a[j+16+i]=h[i+4]*ef;}
    v.a[j+19]-=ef*(c.extra+c.vd);
}
HDEV double wfScore(Lens&v,int j,const WHSeed&r,const WFCtx&c,const double*h,const double*g,int family,
                     int correct,double&suffix,double&power,int&rays,double*diag){
    if(!wfAdmit(c,h))return 1.e38;
    double ttl=0.,petz=0.,soft=0.;
    for(int k=0;k<16;k++){
        double t=v.a[16+k];
        ttl+=t;
        if(k>=8){
            double n=dindex(v,k,1);
            petz+=(1.-1./n)*v.a[k]*((k&1)?-1.:1.);
            if(!((k&1)?(k==15?t>8.:t>1.e-6):t>1.15))return 1.e38;
            soft+=sq(fmin(0.,t-whmin(k)));
        }
    }
    if(!(ttl<91.&&isfinite(ttl)))return 1.e38;
    soft+=.04*sq(fmax(0.,ttl-80.));
    double err=c.tail.compute(c.a,c.b,g,family,h,correct?1.:0.,nullptr);
    if(!(err<2.e-7))return 1.e38;
    power=0.;suffix=0.;
    for(int w=0;w<3;w++){
        WHMap m=walkH(v,w,nullptr),p=r.map[w];
        m.put(0.,ef*r.map[1].a);p.put(0.,ef*r.map[1].a);
        double d=fmax(fabs(m.a-p.a),fabs(m.b-p.b)/ef);
        if(w==1)power=fmax(d,fabs((m.c-p.c)*ef));
        else suffix=fmax(suffix,d);
    }
    if(!(power<3.e-7&&suffix<(correct?3.e-7:.065)))return 1.e38;
    // Keep the final-power chart used by both optimizers, checking its
    // actual correction against the fully reconstructed state.
    double z[NZ],last=v.a[15];
    encode(v,z);chart(v,z);
    if(!(fabs(v.a[15]-last)<1.e-6))return 1.e38;
    double q[5];
    if(!finiteH(v,r,q,rays))return 1.e38;
    if(!(q[1]>-.12&&q[2]>-.86&&q[3]<.095&&q[0]<.55&&q[4]>1.e-7))return 1.e37;
    double cost=sq(q[0])+sq(.4*fmin(q[1],0.))+sq(.045*fmin(0.,q[2]))+
      sq(1.6*fmax(q[3]-.01999,0.))+.00035*soft+sq(.48*(petz-r.petz));
    if(diag){
        diag[3]=cost;
        for(int i=0;i<5;i++)diag[4+i]=q[i];
        diag[9]=ttl;diag[10]=petz-r.petz;diag[11]=err;
        diag[12]=power;diag[13]=suffix;diag[14]=v.a[15]-last;
    }
    return cost;
}


DEV bool wfSame(const Lens&base,const Glass&g,int pos){
 for(int i=0;i<3;i++)if(fabs(g.n[i]-base.n[3*pos+i])>=1.e-11||fabs(g.a[i]-base.al[3*pos+i])>=1.e-11)return false;
 return true;
}
KERNEL void wfScan(const Lens*src,const WHSeed*ref,const WFCtx*ctx,const Glass*cat,const int*ok,
 int n,int k,int mask,int nodes,double scale,int changes,int forceA,int forceB,int off,
 double*cost,int*codes,unsigned long long*stats){
 int id=off+blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n*n)return;
 int j=k*2,a=id/n,b=id%n;
 int len=n*n;
 for(int i=0;i<2;i++){cost[i*len+id]=1.e100;codes[i*len+id]=-1;}
 if((forceA>=0?a!=forceA:!ok[a])||(forceB>=0?b!=forceB:!ok[b]))return;
 const Glass&x=cat[a];const Glass&y=cat[b];
 if((!wfSame(*src,x,k))+(!wfSame(*src,y,k+1))<changes)return;
 atomicAdd(stats,1ULL);
 const WFCtx &c=ctx[k-4];
 WFProbe p;
 double best[2]={1.e35,1.e35};
 #pragma unroll 1
 for(int mode=0;mode<4;mode++){
    if(!((mask>>mode)&1))continue;
    int nr=p.roots(*src,j,c,x,y,mode,scale);
    if(nr)atomicAdd(stats+1,(unsigned long long)nr);
    #pragma unroll 1
    for(int branch=0;branch<nr;branch++){
        double h[8];p.recover(c,branch,h);
        if(!wfAdmit(c,h))continue;
        atomicAdd(stats+2,1ULL);
        #pragma unroll 1
        for(int arm=0;arm<2;arm++){
            double pivot=1.;int steps=0;
            unsigned long long *q=stats+3+arm*6;
            if(arm&&k!=6){
                bool ok=c.tail.correct(c.a,c.b,p.g,mode,h,nodes,pivot,steps);
                if(steps)atomicAdd(q,(unsigned long long)steps);
                if(!ok)continue;
            }
            atomicAdd(q+1,1ULL);
            Lens v=*src;
            wfFill(v,j,c,h,x,y);
            double power,suf;int rays=0;
            double sc=wfScore(v,j,*ref,c,h,p.g,mode,arm,suf,power,rays,nullptr);
            if(rays)atomicAdd(q+2,(unsigned long long)rays);
            if(sc<1.e38)atomicAdd(q+3,1ULL);
            if(sc<1.e35)atomicAdd(q+4,1ULL);
            if(sc<best[arm]){
                if(best[arm]>=1.e35)atomicAdd(q+5,1ULL);
                best[arm]=sc;cost[arm*len+id]=sc;codes[arm*len+id]=2*mode+branch;
            }
        }
    }
 }
}
KERNEL void wfReplay(const Lens*src,const WHSeed*ref,const WFCtx*ctx,const Glass*cat,
 int n,int k,int arm,int nodes,double scale,const double*cost,const int*codes,const int*top,int num,
 Lens*lenses,double*diag,int*bad){
 int u=blockIdx.x*blockDim.x+threadIdx.x;if(u>=num)return;
 int id=top[u],j=2*k,code=codes[id],mode=code/2;
 const WFCtx&c=ctx[k-4];const Glass&x=cat[id/n];const Glass&y=cat[id%n];
 WFProbe p;
 int count=p.roots(*src,j,c,x,y,mode,scale);
 double h[8];p.recover(c,code%2,h);double pivot=1.;int steps=0;
 if(arm&&k!=6&&!c.tail.correct(c.a,c.b,p.g,mode,h,nodes,pivot,steps)){atomicAdd(bad,1);return;}
 Lens v=*src;
 wfFill(v,j,c,h,x,y);
 double power,suf;int rays=0;
 double*z=diag+18*u;
 double sc=wfScore(v,j,*ref,c,h,p.g,mode,arm,suf,power,rays,z);
 if(!(count>code%2&&sc<1.e35&&fabs(cost[id]-sc)<1.e-9)){atomicAdd(bad,1);return;}
 z[0]=id/n;z[1]=id%n;z[2]=code;z[15]=pivot;z[16]=steps;z[17]=id;
 lenses[u]=v;
}

