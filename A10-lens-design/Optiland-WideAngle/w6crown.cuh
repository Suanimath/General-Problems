// Across a buried aperture and a near-contact air layer. Use the actual
// signed curvature as a parameter (d indices may coincide). Two sections
// 0: recover the shared stop curvature. 1: recover the axial thickness.
struct WCap {
    Q4V H[3],V[3],S[3],target;
    double before[3],a[3],b[3];
    double L,T,g,t,k,A,C,lo,range;
    int mode;
    HDEV bool set(const Lens&z,double BFD,double Cref,int section){
        mode=section;
        L=z.a[22]+z.a[25];T=z.a[22];g=z.a[23];t=z.a[24];k=z.a[6];
        lo=mode?fmax(2.,T-7.5):.012; range=(mode?fmin(T+6.,L-.0001):.209)-lo;
        for(int w=0;w<3;w++){
            WHMap m={1.,0.,0.,1.};
            double n=1.;
            for(int j=0;j<5;j++){
                double r=(j&1)?1.:dindex(z,j,w);
                m.put((r-n)*z.a[j],z.a[16+j]/r);n=r;
            }
            double e=m.b/m.a;
            H[w]={m.a,(m.b-e*m.a)/ef};
            V[w]={m.c,(m.d-e*m.c)/ef};
            before[w]=n;a[w]=z.n[9+w];b[w]=z.n[12+w];
            m={1.,0.,0.,1.};n=1.;
            for(int j=10;j<16;j++){
                double r=(j&1)?1.:dindex(z,j,w);
                m.put((r-n)*z.a[j],j<15?z.a[16+j]/r:BFD);n=r;
            }
            S[w]={m.a,m.b}; // before E6, not after E5
            if(w==1){A=-m.b*Cref;C=m.a*Cref;}
        }
        return range>0.&&A>.08&&H[1].x>.08&&g>=0.&&t>0.;
    }
    DEV Q4V coord(Q4V f)const{return {lo+range*f.x,-.317+.491*f.y};}
    DEV void parts(Q4V f,double&K,double&h,double&p,double&u,double&v,double&D,double&q)const{
        K=mode?k:f.x;h=mode?f.x:T;
        p=V[1].x-(a[1]-before[1])*K*H[1].x;
        u=H[1].x+h/a[1]*p;
        v=u+g*f.y;
        D=A-(L-h)*C;
        q=(D-v)*b[1]/t;
    }
    DEV Q4V cleared(Q4V f,int w)const{
        double K,h,p,u,v,D,q;
        parts(f,K,h,p,u,v,D,q);
        Q4V l=V[w]-H[w]*((a[w]-before[w])*K);
        Q4V y=H[w]+l*(h/a[w]);
        l=l*u-y*((p-f.y)*(1.-a[w])/(1.-a[1]));
        y=y*u+l*g;
        l=l*v-y*((f.y-q)*(b[w]-1.)/(b[1]-1.));
        y=y*v+l*(t/b[w]);
        l=l*D-y*((q-C)*(1.-b[w])/(1.-b[1]));
        return y*(D*S[w].x)+l*(S[w].y+(L-h)*S[w].x);
    }
    DEV Q4V poly(Q4V f)const{
        double K,h,p,u,v,D,q;
        parts(f,K,h,p,u,v,D,q);
        return cleared(f,0)-cleared(f,2)-target*(D*u*v);
    }
    DEV bool build(Lens&z,Q4V f)const{
        double K,h,p,u,v,D,q;
        parts(f,K,h,p,u,v,D,q);
        if(!(u>.02&&v>.02&&D>.02&&h>=2.&&L-h>.00005))return false;
        z.a[22]=h;z.a[25]=L-h;z.a[5]=z.a[6]=K;
        z.a[7]=(p-f.y)/(u*(1.-a[1]));
        z.a[8]=(f.y-q)/(v*(b[1]-1.));
        z.a[9]=(q-C)/(D*(1.-b[1]));
        return true;
    }
    DEV Q4V trace(const Lens&z,int w)const{
        Q4V y=H[w],p=V[w];
        p=p-y*((a[w]-before[w])*z.a[6]);y=y+p*(z.a[22]/a[w]);
        p=p-y*((1.-a[w])*z.a[7]);y=y+p*g;
        p=p-y*((b[w]-1.)*z.a[8]);y=y+p*(t/b[w]);
        p=p-y*((1.-b[w])*z.a[9]);
        return (y+p*z.a[25])*S[w].x+p*S[w].y;
    }
    DEV Q4V color(const Lens&z)const{return trace(z,0)-trace(z,2);}
    HDEV int roots(Q4V*found,int&visits,int&cut,double&err)const{
        Q5Patch m;
        for(int i=0;i<24;i++)m.c[i]=poly(coord({(i/4)*.2,(i%4)/3.}));
        m.convert();
        Q4V f={.213765,.72613},x=coord(f),p,q;
        Q4V exact=poly(x);
        err=(m.evaluate(f.x,f.y,p,q)-exact).norm()/(1.+exact.norm());
        if(!(err<5.e-10))return 0;
        return m.roots(found,visits,cut);
    }
};
// Replace other materials at constant d power and reduced thickness.
// Sampling perturbs axial lengths, stop curvature, E3 front and E6 bending.
HDEV bool capStart(Lens&z,const Lens&o,int id,unsigned salt,double span,int mode){
    unsigned seed=177181u*(id+77u)+70383u*salt;
    whrand(seed);whrand(seed);
    double r[]={.0025,.009,.036,.098,.192,.39,.77,1.2,1.68,2.5};
    double h=id==1?0.:span*r[(id-1)%10];
    for(int j=1;j<=6;j++){
        if(j==2||j==3||j==4)continue;
        double n=o.n[3*j+1],m=z.n[3*j+1];
        z.a[2*j]*=(n-1.)/(m-1.);z.a[2*j+1]*=(n-1.)/(m-1.);
        z.a[16+2*j]=fmax(2.00006,z.a[16+2*j]*m/n);
    }
    double b=(2.*whrand(seed)-1.)*h;
    // Ensure the paired runs see equal pseudo-random inputs.
    double j1=whrand(seed),j2=whrand(seed),j3=whrand(seed),j4=whrand(seed);
    z.a[22]=fmax(2.1,o.a[22]*z.n[10]/o.n[10]+2.2*b);
    z.a[23]=fmax(.00033,o.a[23]*exp(.83*h*(j1-.56))+h*.71*j1*j1*j1);
    z.a[24]=fmax(2.00006,o.a[24]*z.n[13]/o.n[13]+h*.93*j2*j2);
    z.a[25]=fmax(.00033,o.a[25]+h*1.46*(j3-.36));
    z.a[6]=z.a[5]=o.a[6]+h*.052*(j4-.84);
    z.a[4]+=h*.0122*(whrand(seed)-.52);
    z.a[3]+=h*.0104*(whrand(seed)-.5);
    double e=h*.014*(whrand(seed)-.5);
    z.a[10]+=e;z.a[11]+=e;
    z.a[26]+=h*1.68*(whrand(seed)-.5);
    for(int i=16;i<=30;i++)if(i!=17)z.a[17]+=o.a[i]-z.a[i];
    return z.a[17]>.001&&z.a[26]>=2.&&z.a[6]>.003;
}

KERNEL void capDraw(const Lens*ref,const Lens*goal,int count,int off,unsigned salt,
          int mode,double strength,double span,double reward,int*stat,double*rows,Lens*bank,double*diag){
    int id=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    double*r=rows+id*WHD;
    r[0]=r[1]=1.e50;
    const Lens&o=*ref;
    Lens v=id?*goal:o;
    WHMap H=walkH(o,1,nullptr);
    double BFD=o.a[31]-H.a/H.c;
    WCap q;
    if(!q.set(o,BFD,H.c,mode))return;
    Q4V target=q.color(o);
    if(id&&!capStart(v,o,id,salt,span,mode))return;
    int cnt[13]={};cnt[0]++;
    if(!q.set(v,BFD,H.c,mode))return;
    q.target=target*(id?strength:1.);
    cnt[1]++;
    Q4V root[12];double err;
    int n=q.roots(root,cnt[2],cnt[3],err);
    cnt[4]=n;cnt[5]=(n>1);cnt[12]=(err>=5.e-10);
    double best=1.e60,rank=1.e55;
    #pragma unroll 1
    for(int j=0;j<n;j++){
        Q4V f=q.coord(root[j]);
        if(!q.build(v,f))continue;
        double fc=(q.color(v)-q.target).norm();
        double old=v.a[15],z[NZ];encode(v,z);chart(v,z);
        WHMap l=walkH(v,1,nullptr);
        double L=0.;for(int a=16;a<=31;a++)L+=v.a[a]-o.a[a];
        double dx=fmax(fmax(fabs(old-v.a[15]),fabs(L)),fmax(fc,fmax(fabs(l.a-H.a),ef*fabs(l.c-H.c))));
        if(!id){
            for(int i=0;i<33;i++)dx=fmax(dx,fabs(v.a[i]-o.a[i]));
            best=fmin(best,dx);continue;
        }
        if(!(dx<5.e-8)){v.a[15]=old;continue;}
        cnt[6]++;
        if(!(fabs(v.a[7])<.205&&fabs(v.a[8])<.205&&fabs(v.a[9])<.19&&v.a[6]>.003&&v.a[6]<.214))continue;
        cnt[7]++;
        double res[9];
        if(!pupilTest(v,res,cnt[8],cnt[9]))continue;
        cnt[10]++;
        if(!(res[1]>-.15&&res[2]>-.72&&res[3]<.135&&res[0]<.55))continue;
        cnt[11]++;
        double petz=irisP(v)-irisP(o);
        double ax=sq(res[0])+sq(.5*fmin(res[1],0.))+sq(.10*fmin(res[2],0.))
             +sq(1.4*fmax(res[3]-.019999,0.))+sq(.89*petz);
        double cost=ax+reward*res[7];
        if(!(cost<rank))continue;
        rank=cost;
        r[0]=ax;r[1]=cost;
        for(int h=0;h<9;h++)r[2+h]=res[h];
        r[11]=v.a[6];r[12]=f.y;r[13]=v.a[22];r[14]=petz;
        r[15]=dx;r[16]=err;r[17]=j;
        bank[id]=v;
    }
    if(!id){diag[0]=best;diag[1]=err;diag[2]=n;diag[3]=cnt[2];diag[4]=cnt[3];diag[5]=target.x;diag[6]=target.y;}
    for(int j=0;j<13;j++)if(cnt[j])atomicAdd(stat+j,cnt[j]);
}
