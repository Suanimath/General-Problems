// The d-line aperture ray visits heights P,u,v,Q at S7..S10. Intersect
// the exact relay with a prescribed path-length Hessian of the fifth glass.
struct Iris {
    double B,P,Q,in,out,s,t,b,h,n;
    HDEV bool init(const WP&ref,const Lens&o,const Lens&v){
        h=v.a[24];n=v.n[13];s=v.a[23];b=h/n;t=v.a[25];
        double r=v.a[22]/v.n[10],z=v.a[26]/v.n[16];
        WHMap H=ref.G;
        double dp=(o.n[10]-v.n[10])*v.a[6],dq=(1.-v.n[16])*v.a[11]-(1.-o.n[16])*o.a[11];
        H.a-=dp*H.b;H.c-=dp*H.d;
        H.c+=dq*H.a;H.d+=dq*H.b;
        double A=H.a-z*H.c,D=H.d-r*H.c;
        B=H.b-r*H.a-z*D;
        double a=ef/(2.*fn);
        in=a*(ref.F.c-v.a[6]*(v.n[10]-v.n[7])*ref.F.a);
        P=a*ref.F.a+r*in;
        Q=A*P+B*in;
        out=H.c*P+D*in;
        return P>1.&&Q>1.&&B>.01&&s>.00015&&t>.00015;
    }
    HDEV int solve(double H,double*roots)const{
        // variable l in [-1,1] is the air momentum just before E5.
        double U[]={P-s,2.*s},N[]={P*(b*Q+t*U[0]),P*t*U[1]},D[]={B*U[0]-s*Q,B*U[1]};
        double C[3]={},G[3]={N[0],N[1],0.},E[3]={-(n-1.)*H+U[0],U[1]-2.*U[0],-2.*U[1]};
        double coef[5]={};
        for(int i=0;i<2;i++)for(int j=0;j<2;j++){
            C[i+j]+=D[i]*D[j];
            G[i+j]-=U[i]*D[j];
            coef[i+j]+=N[i]*(Q*D[j]-N[j])/t;
        }
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)coef[i+j]+=E[i]*C[j]-G[i]*G[j]/h;
        double mag=0.;for(int i=0;i<5;i++)mag=fmax(mag,fabs(coef[i]));
        if(!(mag>1.e-18))return 0;
        for(int i=0;i<5;i++)coef[i]/=mag;
        int num=isolate4sg(coef,roots);
        for(int i=0;i<num;i++)roots[i]=2.*roots[i]-1.;
        return num;
    }
    DEV bool put(double l,Lens&d)const{
        double u=P+s*l,v=P*(b*Q+t*u)/(B*u-s*Q);
        if(!(u>.25&&v>.25&&v<20.))return false;
        double k=(v-u)/b,r=(Q-v)/t;
        d.a[7]=(in-l)/(P*(1.-d.n[10]));
        d.a[8]=(l-k)/(u*(n-1.));
        d.a[9]=(k-r)/(v*(1.-n));
        d.a[10]=(r-out)/(Q*(d.n[16]-1.));
        return isfinite(r+k)&&fabs(r)<1.;
    }
};
DEV double irisP(const Lens&l){
    double e=0.,n=1.;
    for(int k=0;k<16;k++)if(k!=5){
        double v=k%2?1.:dindex(l,k,1);
        e+=(v-n)*l.a[k]/(v*n);n=v;
    }
    return e;
}
DEV bool irisOuter(const Lens&o,Lens&v,double&credit){
    credit=0.;
    for(int j=1;j<8;j++)if(j==1||j==6||j==7){
         double n=o.n[3*j+1],m=v.n[3*j+1],f=(n-1.)/(m-1.);
         v.a[2*j]=o.a[2*j]*f;v.a[2*j+1]=o.a[2*j+1]*f;
         double a=v.a[16+2*j]=o.a[16+2*j]*m/n;
         if(a<2.||fabs(v.a[2*j+1])>.152)return false;
         credit+=o.a[16+2*j]-a;
    }
    v.a[11]=o.a[11]*(1.-o.n[16])/(1.-v.n[16]);
    return v.n[7]==o.n[7]&&v.n[1]==o.n[1];
}
HDEV double irisColors(const Lens&v,const Lens&old){
   BWray a,b,x,y;
   double z=0.;
   for(int w=0;w<=2;w+=2){
      a.run(v,0,w);b.run(v,1,w);
      x.run(old,0,w);y.run(old,1,w);
      z+=sq(a.y-x.y)+sq(b.y-y.y);
   }
   return sqrt(z*.25);
}
KERNEL void irisScan(const Lens*src,const Lens*dest,int total,int off,unsigned salt,
    double lo,double hi,int mode,int wide,double reward,int*stat,double*diag,Lens*bank,double*check){
    int id=blockIdx.x*blockDim.x+threadIdx.x+off;
    if(id>=total)return;
    double*row=diag+4*id*WHD;
    for(int k=0;k<4;k++)row[k*WHD]=row[k*WHD+1]=1.e58;
    const Lens&o=*src;Lens v=id?*dest:o;
    WP f;f.init(o);
    double credit;
    if(!irisOuter(o,v,credit))return;
    unsigned rng=9157237u*(salt+479u)+549119u*(31u+id);
    whrand(rng);whrand(rng);
    BWray d;d.run(o,0,1);
    double oldH=d.gram(o,d,4),target=oldH,petz=irisP(o);
    if(id){
        double base[]={.012,.039,.13,.43,.83,1.3,1.75,2.25};
        double s=base[(id-1)&7]*(wide?1.75:1.);
        double q=whrand(rng),u=whrand(rng),p=whrand(rng),x=whrand(rng),y=whrand(rng);
        if(mode==0){
            v.a[23]=.00034+fmax(0.,o.a[23]-.00034)*exp(-s)+1.8*s*q*q;
            v.a[25]=.00034+fmax(0.,o.a[25]-.00034)*exp(-s)+1.76*s*u*u;
            v.a[24]=2.00006+1.18*s*p*p;
            v.a[26]=2.00006+(o.a[26]-2.)*exp(s*(x-.52))+.67*s*(x-.43);
        }else{
            v.a[23]=.00034+4.15*q*q;
            v.a[25]=.00034+3.7*u*u*u;
            v.a[24]=2.00006+2.38*p*p*p;
            v.a[26]=2.00006+4.95*x;
        }
        double u6=whrand(rng);
        if(mode||wide)v.a[11]+=(u6-.5)*(mode?.055:.02*s);
        double L=f.g+credit;
        v.a[22]=L-v.a[23]-v.a[24]-v.a[25]-v.a[26];
        if(!(v.a[22]>2.00005&&v.a[26]>2.00005))return;
        target=lo+y*(hi-lo);
    }
    int ns[WHK]={};ns[0]++;
    Iris p;
    if(!p.init(f,o,v))return;
    ns[1]++;
    double root[4],best=1.e60;
    int num=p.solve(target,root);ns[2]+=num;ns[3]+=num>1;
    #pragma unroll 1
    for(int k=0;k<num;k++){
        if(!p.put(root[k],v))continue;
        WP g;g.init(v);BWray r;r.run(v,0,1);
        double recover=fmax(f.H.err(g.H),fabs(r.gram(v,r,4)-target));
        recover=fmax(recover,fabs(g.len-f.len+v.a[28]+v.a[30]-o.a[28]-o.a[30]));
        if(!id){
            for(int j=0;j<=32;j++)recover=fmax(recover,fabs(v.a[j]-o.a[j]));
            best=fmin(best,recover);continue;
        }
        if(!(recover<3.e-7))continue;
        ns[4]++;
        if(!(fabs(v.a[7])<.184&&fabs(v.a[8])<.173&&fabs(v.a[9])<.17&&fabs(v.a[10])<.17))continue;
        ns[5]++;
        if(v.a[23]+sag(v.a[8],5.1)-sag(v.a[7],5.1)<-.32||
           v.a[25]+sag(v.a[10],5.2)-sag(v.a[9],5.2)<-.32)continue;
        ns[6]++;
        double z[NZ];encode(v,z);chart(v,z);
        double q[9];
        if(!pupilTest(v,q,ns[7],ns[8]))continue;
        ns[9]++;
        if(!(q[1]>-.17&&q[2]>-.95&&q[3]<.13&&q[0]<.54))continue;
        ns[10]++;
        double *y=row+k*WHD;
        double offP=irisP(v)-petz,c=irisColors(v,o);
        y[0]=sq(q[0])+sq(.48*fmin(q[1],0.))+sq(.059*fmin(q[2],0.))+sq(1.3*fmax(q[3]-.019999,0.))+sq(.55*offP);
        y[1]=y[0]+reward*q[7]+.52*sq(c);
        for(int j=0;j<9;j++)y[2+j]=q[j];
        y[11]=target;y[12]=v.a[23];y[13]=v.a[25];y[14]=offP;y[15]=recover;y[16]=c;y[17]=root[k];
        bank[4*id+k]=v;
    }
    if(!id){check[0]=best;check[1]=oldH;check[2]=petz;check[3]=num;}
    for(int k=0;k<WHK;k++)if(ns[k])atomicAdd(stat+k,ns[k]);
}
