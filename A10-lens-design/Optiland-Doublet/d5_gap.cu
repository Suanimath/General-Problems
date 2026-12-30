// Two compactifications. r=H/(H+gap*u); z=B/(B+T).
// B=H+gap*u; ell=B*c3; v=-T*c4; D=BFD/(B+T).
// All inputs have outward interval endpoints. No finite length cutoff.
DX bool absorb(I &dest,I a,I b){
    // a * dest = b
    if(a.nz())return narrow(dest,b/a);
    return compatible(a*dest,b);
}
DX I agree(I x,I y){return meet(x,y);}
DX I S0(){return I(0.,1.);}
DX I one(){return I(1.);}
struct Gap {
    const double* tab;
    I r,c,F,v,z,D;  // compact box
    I H,u,m,q,mc,ib,Ac,g,d,x,E[3],b[3],dev[3],sigma[3];
    I allowed,first0,first,lam,coef,M,tau;
    DX I at(int i){return loadI(tab+2*i);}
    DX I ray(int a,int w,int k){return at(12+21*a+3*w+k);}
    DX I incoming(I P,I Y){
        I end=P/u;
        return meet(end+r*(Y/H-end),Y/H+(one()-r)*(end-Y/H));
    }
    DX void init(const double *in,const double *src){
        tab=src;r=loadI(in);c=loadI(in+2);F=loadI(in+4);v=loadI(in+6);z=loadI(in+8);D=loadI(in+10);
        H=at(1);u=at(4);m=at(10);q=m-one();mc=at(9)-at(11);
    }
    DX void write(double *a){
        storeI(a,r);storeI(a+2,c);storeI(a+4,F);storeI(a+6,v);storeI(a+8,z);storeI(a+10,D);
    }
    DX void modes(){
        ib=r/H;
        Ac=(u+F)/q;g=(u+c)/m;d=(u-q*c)/m;
        lam=Ac-g;x=Ac-c-d*v;
        for(int i=0;i<3;i++){
            if(i==1){b[i]=one();sigma[i]=u;dev[i]=I(0.);E[i]=F;continue;}
            I a=at(3+i)/u;
            b[i]=a+r*(at(i)/H-a);
            I dr=r*(at(3+i)-u*at(i)/H)/b[i];
            sigma[i]=u+dr;
            I mi=at(9+i),dm=mi-m;
            dev[i]=(dr-dm*g)/mi;
            E[i]=F+dm*Ac-dr+(mi-one())*dev[i]*v;
        }
        first0=(at(3)*at(2)-at(5)*at(0))/(H*b[0]*b[2]*mc);
        first=r*first0;
        tau=sym(I(.10000000000000002)*ib*E[0]*E[2]/mc);
        allowed=first-Ac+tau;
        coef=(dev[0]+dev[2])*lam-dev[0]*dev[2]*(one()-v);
        M=d*lam+coef;
    }
    __device__ int para(int n){
        for(int pass=0;pass<n;pass++){
            modes();
            I a=Ac-c;
            if(!narrow(z,I(0.,inverse(one()+I(2.)*ib).b)))return 1;
            if(!narrow(v,I(v.a,(m*Ac/u).b)))return 2;
            if(!absorb(z,x+v,x)||!compatible(z*v,(one()-z)*x))return 3;
            if(!absorb(z,M+allowed,M)||!compatible(z*allowed,(one()-z)*M))return 4;
            if(!absorb(v,(first-g+tau)*d+coef,allowed*a))return 5;
            if(!absorb(v,z+(one()-z)*d,(one()-z)*a))return 6;
            if(!absorb(F,one()-z,q*((c+d*v)*(one()-z)+v*z)-u*(one()-z)))return 7;
            if(!absorb(c,(one()-v*q/m)*(one()-z),(Ac-v*u/m)*(one()-z)-v*z))return 8;
            if(!absorb(r,first0*z,(Ac-tau)*z+M*(one()-z)))return 9;
            if(!absorb(c,lam*q*(one()-z),(u*lam+m*coef)*(one()-z)-m*allowed*z))return 10;
            if(!absorb(F,z,q*((first+tau)*z-M*(one()-z))-u*z))return 11;
            if(!narrow(D,I((I(60.)*z*ib).a,D.b)))return 12;
            // Monotone necessity for finite physical lengths.
            if(!(r.b>0.&&z.b>0.&&z.a<1.))return 13;
        }
        modes();
        return 0;
    }
    // Necessary conditions from rays already traced up to surface 2.
    __device__ int special(int j,int k,const double*prefix){
        I l=ray(j,0,k),p=ray(j,1,k),w=ray(j,2,k);
        I X=incoming(l,ray(j,3,k)),Y=incoming(p,ray(j,4,k));
        if(!compatible(p+c*Y,I(-1.,1.)))return 14;
        if(!absorb(c,Y,I(-1.,1.)-p))return 15;
        if(j==0 && r.a>0.){
            // A positive height moving outwards forces a common mechanical
            // radius. Allow a small backward tolerance at this check only.
            I rad=ray(j,5,k)-I(2.e-8);
            I gap=H*((one()-r)/r)/u;
            I c2=loadI(prefix+2);
            I sag=c2*sq(rad)/(one()+root(one()-sq(c2*rad)))-gap-I(1.1e-9);
            if(sag.a>0.){
                if(sag.a>rad.b)return 16;
                I lm=I(2.)*sag/(sq(rad)+sq(sag));
                if(!narrow(c,I((lm*H/r).a,c.b)))return 17;
            }
        }
        I W=w-c*(l*X+p*Y)/w,rr=(sq(X)+sq(Y))/sq(w);
        I h=sq(W)-sq(c)*rr;
        if(h.b<0.||W.b<=0.)return 18;
        if(!(h.a>0.&&W.a>0.))return 0;
        I J=root(h),span=c*rr/(W+J),mi=at(9+k);
        I bend=(sq(mi)-one())/(root(sq(mi)-one()+h)+J);
        I dy=(bend/w-(mi-one()))*Y+bend*p*span;
        I B=mi*Y+dy,P=p-c*((mi-one())*Y+dy);
        I den=k==1 ? r*(p-u*ray(j,4,k)/H)-g*dy : P-d*B;
        I ua=p+c*Y-Ac*B;
        if(!absorb(v,den,ua+I(-1.,1.)))return 19;
        I U=meet(ua-v*den,(one()-v)*P-x*B);
        if(empty(U))return 20;
        if(U.minsq()>1.)return 21;
        if(k!=1 || (j!=2&&j!=3))return 0;
        // Meridional chief rays are exactly in the y-z plane.
        if(!(U.maxsq()<1.&&P.maxsq()<sq(m).a))return 0;
        I a=root(sq(m)-sq(P)),t=root(one()-sq(U)),i=root(sq(m)-sq(U));
        I norm=sq(m)-P*U+a*i;
        if(norm.a<=0.)return 0;
        I L=inverse(m)-sq(U)*(inverse(one()+t)-inverse(m+i))/m
               -(i-t)*(P*U-(m-a)*(m-i))/(m*norm);
        I out=U+L*(P-U);
        if(out.minsq()>1.)return 22;
        if(!(out.maxsq()<1.))return 0;
        I tan=j==2?I(.02618592156918,.02618592156920):I(.05240777928303,.05240777928306);
        I target=I(.994999999999,1.005000000001)*tan*ib*z*root(one()-sq(out))/F;
        I order=L*(B*z+P*(one()-z));
        if(!absorb(D,out,target-order))return 23;
        if(!absorb(z,L*(B-P)-I(.994999999999,1.005000000001)*tan*ib*root(one()-sq(out))/F,-L*P-out*D))return 24;
        return 0;
    }
};
extern "C" __global__ void gap5(const double*table,const double*prefix,double*boxes,
          int*code,int count,int rounds,int shots){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    double *row=boxes+12*i;
    Gap p;p.init(row,table);
    int a=0;
    for(int rep=0;rep<rounds&&!a;rep++){
        a=p.para(3);
        for(int l=0;l<shots&&!a;l++){
            int j=l%7,k=(l/7+1)%3;
            if(k==0||k==2){if(j!=0&&j!=4&&j!=1)continue;}
            a=p.special(j,k,prefix);
        }
    }
    if(!a)a=p.para(2);
    if(!a)p.write(row);
    code[i]=a;
}
