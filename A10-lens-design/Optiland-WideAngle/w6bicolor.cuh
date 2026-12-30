// Achromatize a fixed prefix using two free ray heights of E7--E8.
// Resulting 2-vector after multiplying by u*v is bicubic on any positive box.
struct WV {
   double x,y;
   DEV WV operator+(WV b)const{return {x+b.x,y+b.y};}
   DEV WV operator-(WV b)const{return {x-b.x,y-b.y};}
   DEV WV operator*(double t)const{return {x*t,y*t};}
   DEV double det(WV b)const{return x*b.y-y*b.x;}
   DEV double norm()const{return fmax(fabs(x),fabs(y));}
};
struct BiPatch {
    WV c[16];
    DEV static void invert(WV*q,int d){
        WV a=q[0],b=q[d],x=q[2*d],y=q[3*d];
        q[d]=b*3.-x*1.5-a*(5./6.)+y*(1./3.);
        q[2*d]=x*3.-b*1.5-y*(5./6.)+a*(1./3.);
    }
    DEV void convert(){
        for(int i=0;i<4;i++)invert(c+i*4,1);
        for(int i=0;i<4;i++)invert(c+i,4);
    }
    DEV static WV cubic(const WV*p,int d,double t,WV&der){
        double r=1.-t;
        WV a=p[0]*(r*r)+p[d]*(2.*r*t)+p[2*d]*(t*t);
        WV b=p[d]*(r*r)+p[2*d]*(2.*r*t)+p[3*d]*(t*t);
        der=(b-a)*3.;
        return a*r+b*t;
    }
    DEV WV evaluate(double u,double v,WV&du,WV&dv)const{
        WV t[4],s[4],z;
        for(int i=0;i<4;i++)t[i]=cubic(c+4*i,1,v,s[i]);
        dv=cubic(s,1,u,z);
        return cubic(t,1,u,du);
    }
    DEV static void slice(const WV*q,int d,WV*p,double x,double h){
        WV a,b;p[0]=cubic(q,d,x,a);p[3*d]=cubic(q,d,x+h,b);
        p[d]=p[0]+a*(h/3.);p[2*d]=p[3*d]-b*(h/3.);
    }
    // Test zero in the projections of a Bernstein hull on row axes
    // and on the two normals to the locally predicted image of the box.
    HDEV bool inside(double x,double y,double h,double k)const{
        WV t[16],q[16];
        for(int i=0;i<4;i++)slice(c+i,4,t+i,x,h);
        for(int i=0;i<4;i++)slice(t+4*i,1,q+4*i,y,k);
        WV a=q[15]+q[12]-q[3]-q[0],b=q[15]+q[3]-q[12]-q[0];
        int mask=255;
        double e=3.e-13,ea=e*a.norm(),eb=e*b.norm();
        for(int i=0;i<16;i++){
            WV z=q[i];
            double r=z.det(a),s=z.det(b);
            mask&=(z.x>e)+2*(z.x<-e)+4*(z.y>e)+8*(z.y<-e)+
                  16*(r>ea)+32*(r<-ea)+64*(s>eb)+128*(s<-eb);
            if(!mask)return true;
        }
        return !mask;
    }
    HDEV bool newton(double&u,double&v)const{
        for(int j=0;j<10;j++){
            WV a,b,z=evaluate(u,v,a,b);
            if(z.norm()<5.e-14)return true;
            double h=a.det(b);
            if(fabs(h)<1.e-17)return false;
            u-=z.det(b)/h;v-=a.det(z)/h;
            if(!(u>-.06&&u<1.06&&v>-.06&&v<1.06))return false;
        }
        return false;
    }
    HDEV int roots(WV*r,int&visits,int&cut)const{
        int stack[24],n=1,num=0;
        stack[0]=1;
        while(n>0&&visits<140){
            ++visits;
            int id=stack[--n],depth=31-__clz((unsigned)id);
            double x=0.,y=0.,h=1.,k=1.;
            for(int i=1;i<=depth;i++){
                int b=(id>>(depth-i))&1;
                if(i&1){h*=.5;x+=h*b;}else{k*=.5;y+=k*b;}
            }
            if(!inside(x,y,h,k))continue;
            if(depth<14){stack[n++]=id*2+1;stack[n++]=id*2;continue;}
            double u=x+h*.5,v=y+k*.5;
            if(!newton(u,v)||u<0.||u>1.||v<0.||v>1.)continue;
            bool duplicate=false;
            WV s={u,v};
            for(int i=0;i<num;i++)duplicate|=(r[i]-s).norm()<1.e-7;
            if(!duplicate){if(num<12)r[num++]=s;else ++cut;}
        }
        if(n)++cut;
        return num;
    }
};
struct BiSystem {
    WHMap P[3];
    double aim[3],t,g,h,A,C,V,n,m,L,U,F,G;
    WV target;
    HDEV void prefix(const Lens&v){
        for(int i=0;i<3;i++){
           WHMap H={1.,0.,0.,1.};
           double r=1.;
           for(int j=0;j<12;j++)if(j!=5){
              double e=j%2?1.:dindex(v,j,i);
              if(j==6)aim[i]=H.b/H.a;
              H.put(v.a[j]*(e-r),v.a[16+j]/e);r=e;
           }
           P[i]=H;
        }
        n=v.n[19];m=v.n[22];t=v.a[28]/n;g=v.a[29];h=v.a[30]/m;
    }
    DEV WV output(const Lens&v,int i)const{
        double x=v.n[18+i],y=v.n[21+i];
        WHMap M=P[i];
        M.put((x-1.)*v.a[12],t*n/x);M.put((1.-x)*v.a[13],g);
        M.put((y-1.)*v.a[14],h*m/y);M.put((1.-y)*v.a[15],V);
        return {M.a*(ef/(2.*fn)),(M.b-aim[i]*M.a)*.57735026918962576451};
    }
    DEV WV color(const Lens&v)const{return output(v,0)-output(v,2);}
    HDEV void goal(const Lens&v){
        prefix(v);
        WHMap d=P[1];
        d.put((n-1.)*v.a[12],t);d.put((1.-n)*v.a[13],g);
        d.put((m-1.)*v.a[14],h);d.put((1.-m)*v.a[15],0.);
        A=d.a;C=d.c;V=-A/C;target=color(v);
    }
    DEV bool domain(){
        double a=P[1].a;
        L=fmax(.068,a+t*(P[1].c-.15*(n-1.)*a));
        U=a+t*(P[1].c+.15*(n-1.)*a);
        F=fmax(.056,A-h*(C+.15*(m-1.)*A));G=A-h*(C-.15*(m-1.)*A);
        return a>.1&&g>.001&&U>L&&G>F;
    }
    DEV WV physical(WV z)const{return {L+(U-L)*z.x,F+(G-F)*z.y};}
    DEV void restore(Lens&v,WV uv)const{
        double u=uv.x,w=uv.y,a=P[1].a;
        double i=(u-a)/t,j=(w-u)/g,k=(A-w)/h;
        v.a[12]=(P[1].c-i)/((n-1.)*a);v.a[13]=(i-j)/((1.-n)*u);
        v.a[14]=(j-k)/((m-1.)*w);v.a[15]=(k-C)/((1.-m)*A);
    }
    HDEV int roots(Lens&v,WV*found,int&visits,int&cut,double&err)const{
        BiPatch patch;
        for(int i=0;i<16;i++){
           WV z=physical({(i/4)/3.,(i%4)/3.});
           restore(v,z);
           patch.c[i]=(color(v)-target)*(z.x*z.y);
        }
        patch.convert();
        WV x={.3721,.8913},z=physical(x),a,b;
        restore(v,z);
        err=(patch.evaluate(x.x,x.y,a,b)-(color(v)-target)*(z.x*z.y)).norm();
        if(!(err<5.e-10))return 0;
        return patch.roots(found,visits,cut);
    }
};
KERNEL void bcDraw(const Lens*ref,const Lens*start,const Lens*goal,int count,int off,unsigned salt,
          double strength,double spread,double reward,int*stat,double*rows,Lens*bank,double*diag){
    int id=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    double*r=rows+id*WHD;
    r[0]=r[1]=1.e50;
    const Lens&o=*ref;
    Lens v=id?*goal:o;
    BiSystem q;q.goal(o);
    if(id){
        BiSystem initial=q;
        initial.prefix(*start);
        q.target=q.target*strength+initial.color(*start)*(1.-strength);
        unsigned seed=48311u*(id+4u)+salt*993151u;
        whrand(seed);whrand(seed);
        const double base[]={.001,.019,.061,.145,.32,.68,1.25,2.25};
        double k=spread*base[(id-1)%8];
        double a=whrand(seed),b=whrand(seed),c=whrand(seed),d=whrand(seed),e=whrand(seed),f=whrand(seed),g=whrand(seed);
        double length=0.;
        for(int j=26;j<=30;j++)length+=start->a[j];
        double z=start->n[19]/v.n[19];
        v.a[26]=fmax(2.00006,start->a[26]+1.65*k*(2.*g-1.));
        v.a[27]=fmax(.00032,start->a[27]+2.48*k*(2.*a-1.));
        v.a[28]=fmax(2.00006,start->a[28]*z+3.4*k*(b-.26));
        v.a[30]=2.00006+(start->a[30]-2.)*exp(-k)+.93*k*c*c*c;
        v.a[29]=length-v.a[26]-v.a[27]-v.a[28]-v.a[30];
        double p=.01*k*(d-.5);
        v.a[10]+=(id&8)?.0:p+.024*k*(f-.5);
        v.a[11]+=p+.034*k*(e-.5);
        if(!(v.a[29]>.001))return;
    }
    int cnt[13]={};cnt[0]++;
    q.prefix(v);
    if(!q.domain())return;
    cnt[1]++;
    WV found[12];
    double err;
    int n=q.roots(v,found,cnt[2],cnt[3],err);
    cnt[4]=n;cnt[5]=(n>1);cnt[12]=(err>=5.e-10);
    double best=1.e60,rank=1.e55;
    #pragma unroll 1
    for(int j=0;j<n;j++){
        WV uv=q.physical(found[j]);
        q.restore(v,uv);
        WV y=q.color(v)-q.target;
        double dx=y.norm();
        double old=v.a[15],z[NZ];encode(v,z);chart(v,z);
        dx=fmax(dx,fabs(old-v.a[15]));
        WHMap l=walkH(v,1,nullptr);
        dx=fmax(dx,fmax(fabs(l.a-v.a[31]*l.c-q.A),fabs(l.c-q.C)));
        if(!id){
            for(int i=0;i<33;i++)dx=fmax(dx,fabs(v.a[i]-o.a[i]));
            best=fmin(best,dx);continue;
        }
        if(!(dx<5.e-8))continue;
        cnt[6]++;
        if(!(fabs(v.a[13])<.143&&fabs(v.a[14])<.136&&fabs(v.a[12])<.14&&fabs(v.a[15])<.14))continue;
        cnt[7]++;
        double res[9];
        if(!pupilTest(v,res,cnt[8],cnt[9]))continue;
        cnt[10]++;
        if(!(res[1]>-.15&&res[2]>-.72&&res[3]<.135&&res[0]<.55))continue;
        cnt[11]++;
        double petz=irisP(v)-irisP(o);
        double ax=sq(res[0])+sq(.5*fmin(res[1],0.))+sq(.10*fmin(res[2],0.))
             +sq(1.4*fmax(res[3]-.019999,0.))+sq(.89*petz);
        double s=ax+reward*res[7];
        if(!(s<rank))continue;
        rank=s;
        r[0]=ax;r[1]=s;
        for(int h=0;h<9;h++)r[2+h]=res[h];
        r[11]=uv.x;r[12]=uv.y;r[13]=v.a[28];r[14]=petz;
        r[15]=dx;r[16]=err;r[17]=j;
        bank[id]=v;
    }
    if(!id){diag[0]=best;diag[1]=err;diag[2]=n;diag[3]=cnt[2];diag[4]=cnt[3];diag[5]=q.target.x;diag[6]=q.target.y;}
    for(int j=0;j<13;j++)if(cnt[j])atomicAdd(stat+j,cnt[j]);
}
