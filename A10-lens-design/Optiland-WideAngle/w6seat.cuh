// Move the E3-E4 bond to E4-E5. Surface labels are the identities of
// complete, eight-element prescriptions. No additional dummy material.
DEV WHMap seatBefore(const Lens&u){
    WHMap R={1,0,0,1};
    double g=u.n[7],n=u.n[10],m=u.n[13];
    R.put((n-g)*u.a[6],u.a[22]/n);
    R.put((1.-n)*u.a[7],u.a[23]);
    R.put((m-1.)*u.a[8],u.a[24]/m);
    R.put((1.-m)*u.a[9],0.);
    return R;
}
DEV WHMap seatAfter(const Lens&z){
    WHMap R={1,0,0,1};
    double l=z.n[7],n=z.n[10],m=z.n[13];
    R.put((1.-l)*z.a[5],z.a[21]);
    R.put((n-1.)*z.a[6],z.a[22]/n);
    R.put((1.-n)*z.a[7],z.a[23]);
    R.put((m-1.)*z.a[8],z.a[24]/m);
    R.put((1.-m)*z.a[9],0.);
    return R;
}
DEV double seatP(const Lens&v){
    double l=v.n[7],n=v.n[10],m=v.n[13];
    return (1.-l)*v.a[5]/l+(n-1.)*(v.a[6]-v.a[7])/n+(m-1.)*(v.a[8]-v.a[9])/m;
}
HDEV bool seatSolve(const Lens&o,Lens&v,double c,double d,double g,double h,double y,
                    bool glue,double&error){
    const double l=v.n[7],n=v.n[10],m=v.n[13];
    WHMap R=seatBefore(o);
    double p=(1.-l)*c;
    double A=R.a+p*R.b,C=R.c+p*R.d,B=R.b-g*A,D=R.d-g*C;
    double T=o.a[22]+o.a[23]+o.a[24],a=T-g-h-y;
    if(!(a>1.98&&y>=1.99999&&fabs(B)>1.e-6))return false;
    double b=a/n,w=y/m,s=(1.-n)*d;
    if(glue){
        if(!(fabs(m-n)>1.e-6))return false;
        double k=(b+w-B)/(b*w);
        v.a[7]=v.a[8]=k/(m-n);
        v.a[6]=(1.-w*k-A)/(B*(n-1.));
        v.a[9]=(1.-b*k-D)/(B*(1.-m));
    }else{
        double Y=1.-s*b,J=b+h*Y;
        if(!(fabs(J)>1.e-6))return false;
        double k=(J+w*Y-B)/(J*w);
        double x=(1.-w*k)*(1.-h*s)-w*s;
        v.a[7]=d;v.a[8]=k/(m-1.);
        v.a[6]=(x-A)/(B*(n-1.));
        v.a[9]=(Y-J*k-D)/(B*(1.-m));
    }
    v.a[5]=c;v.a[21]=g;v.a[22]=a;v.a[23]=h;v.a[24]=y;
    error=seatAfter(v).err(R);
    error=fmax(error,fabs(T-g-h-y-a));
    return isfinite(error+v.a[6]+v.a[9])&&error<1.e-8;
}
KERNEL void seatStart(const Lens*src,const Lens*dest,int N,int off,unsigned salt,
                      int bonded,int stop,double reward,int*stats,double*rows,Lens*bank,double*reg){
    int j=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    const Lens&o=*src;
    if(!j){
        // Algebraic limit only. No tracing the fictitious null air layer.
        Lens a=o;
        double e=1.e35;
        if(seatSolve(o,a,o.a[5],o.a[7],0.,o.a[23],o.a[24],false,e)){
            for(int k=4;k<=9;k++)e=fmax(e,fabs(o.a[k]-a.a[k]));
            reg[0]=e;
        }
    }
    unsigned rng=(j+19)*68530817u+salt*131181371u;
    if(!rng)rng=713;
    whrand(rng);whrand(rng);
    // Common random numbers for the air-spaced and bonded designs.
    double u=whrand(rng),v=whrand(rng),w=whrand(rng),x=whrand(rng),y=whrand(rng);
    double t=(j%4==0?.018:j%4==1?.18:j%4==2?1.2:4.);
    double g=.00045+t*u*u;
    double h=bonded?0.:o.a[23]+t*.18*w*w;
    double d=o.a[7]+(j&4?.07:.003)*(2.*x-1.);
    double b=o.a[24]+(j&8?.08:3.)*y*y;
    double c=j%3==0?-.14+.314*v:j%3==1?.03+.099*v:.165-.086*v*v;
    Lens a=*dest;
    double *r=rows+WHD*j;r[0]=r[1]=1.e35;
    atomicAdd(stats,1);
    double err;
    if(!seatSolve(o,a,c,d,g,h,b,bonded,err))return;
    atomicAdd(stats+1,1);
    if(!(fabs(a.a[5])<.185&&fabs(a.a[6])<.186&&fabs(a.a[7])<.160&&
        fabs(a.a[8])<.166&&fabs(a.a[9])<.165))return;
    atomicAdd(stats+2,1);
    double z[NZ];encode(a,z);chart(a,z);
    err=fmax(err,seatAfter(a).err(seatBefore(o)));
    err=fmax(err,fabs(a.a[15]-o.a[15]));
    if(stop==5){
        err=fmax(err,fabs(a.a[32]-o.a[32]));
        err=fmax(err,fabs(a.a[35]-o.a[35]));
        err=fmax(err,fabs(a.a[36]-o.a[36]));
    }
    if(!(err<2.e-7&&a.a[32]>1.e-3))return;
    atomicAdd(stats+3,1);
    bool rim=a.a[20]+sag(a.a[5],5.)-sag(a.a[4],5.)>.60&&
          g+sag(a.a[6],4.2)-sag(a.a[5],4.2)>-.35&&
          a.a[22]+sag(a.a[7],5.)-sag(a.a[6],5.)>.30&&
          h+sag(a.a[8],5.)-sag(a.a[7],5.)>-.35;
    if(!rim)return;
    atomicAdd(stats+4,1);
    int rays=0,tries=0;bool ok=pupilTest(a,r+2,rays,tries);
    atomicAdd(stats+5,rays);atomicAdd(stats+6,tries);
    if(!ok)return;
    atomicAdd(stats+7,1);
    if(!(r[3]>-.045&&r[4]>-.32&&r[5]<.18))return;
    atomicAdd(stats+8,1);
    double ps=seatP(a)-seatP(o);
    double cost=sq(r[2])+sq(4.*fmin(0.,r[3]))+sq(.6*fmin(0.,r[4]))+sq(fmax(0.,r[5]-.020));
    r[0]=cost;r[1]=cost+reward*r[9]+.35*sq(ps);
    r[11]=a.a[5];r[12]=g;r[13]=a.a[6];r[14]=a.a[7];r[15]=a.a[8];
    r[16]=ps;r[17]=err;
    bank[j]=a;
}

