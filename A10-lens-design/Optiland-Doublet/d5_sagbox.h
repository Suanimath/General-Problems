// Keep the four dimensionless shape coordinates and two Seidel coefficients.
// Every arithmetic enclosure uses the active directed interval backend.
struct Matrix5{
    I R,H,la,W,Sstar,Qstar,n,m,B,b,Z,v,S,Q,U,p[4];
    DX void load(const double*T,const double*F,const double*G){
        const I one(1.);
        R=T[0];H=T[1];la=T[2];W=T[3];Sstar=T[4];Qstar=T[5];n=F[1];m=G[1];
        B=one;b=I(0.);Z=I(0.);v=one;S=I(0.);Q=I(0.);
        for(int j=0;j<3;j++){
            I x=j==1?n:one,y=j==0?n:(j==1?one:m);
            I c=j==0?R:(j==1?one:la),d=j==0?H:(j==1?W:I(0.));
            I a=Z+x*c*B,l=v+x*c*b;
            I phi=c*(y-x),t=phi/(x*y),J=x*y*sq(c),r=d/(y*sq(y));
            Z=Z-phi*B;v=v-phi*b;
            S=S+t*sq(B)*(I(2.)*sq(a)-J*sq(B))+r*sq(sq(Z));
            Q=Q+t*B*(b*sq(a)+B*a*l-J*sq(B)*b)+r*sq(Z)*Z*v;
            B=B+d*Z/y;b=b+d*v/y;
            if(j==1)U=Z;
        }
        I t=inverse(m*sq(m-one)),A=sq(m)+m+one;
        p[0]=t*sq(m)*m-v*Sstar;
        p[1]=Z*(t*m*A+Qstar);
        p[2]=t*A*sq(Z);
        p[3]=t*Z*sq(Z)+v*S-Z*Q;
    }
    DX I eval(I x)const{return p[0]+x*(p[1]+x*(p[2]+x*p[3]));}
    DX I rate(I x)const{return p[1]+x*(I(2.)*p[2]+x*(I(3.)*p[3]));}
    DX double midpointEval(double x)const{
        return midpoint5(p[0])+x*(midpoint5(p[1])+x*(midpoint5(p[2])+x*midpoint5(p[3])));
    }
    DX int sign(I x)const{return !x.valid()?0:x.a>0.?1:(x.b<0.?-1:0);}
    DX int variations(double lo,double hi)const{
        // Cubic Bernstein control values with no division by a leading term.
        I L(lo),U(hi),r=(U-L)/I(3.);
        I a=eval(L),b=eval(U);
        int s[4]={sign(a),sign(a+r*rate(L)),sign(b-r*rate(U)),sign(b)};
        int k=0;
        for(int j=0;j<4;j++){
            if(!s[j])return -1;
            if(j&&s[j]!=s[j-1])++k;
        }
        return k;
    }
    DX bool bracket(double lo,double hi,I& box)const{
        const int sl=sign(eval(I(lo))),sr=sign(eval(I(hi)));
        if(sl*sr!=-1)return false;
        double l=lo,r=hi;
        for(int j=0;j<51;j++){
            double p=.5*(l+r);
            if(sl*midpointEval(p)>0.)l=p;else r=p;
        }
        for(double e=2.e-14;e<3.e-5;e*=16.){
            const double a=fmax(lo,l-e),b=fmin(hi,r+e);
            if(a<b&&sign(eval(I(a)))==sl&&sign(eval(I(b)))==sr){
                box=I(a,b);return true;
            }
        }
        return false;
    }
    DX int isolate(double hi,I*roots,int& divisions)const{
        // Every interval touched has an unambiguous Bernstein sign test.
        // Endpoints with uncertain signs are unclassified, not excluded.
        double stack[36];stack[0]=hi;int n=1,count=0;double lo=0.;
        divisions=0;
        while(n){
            if(++divisions>512)return -3;
            double b=stack[n-1];int v=variations(lo,b);
            if(v<0)return -1;
            if(v==1){
                if(count>=3||!bracket(lo,b,roots[count]))return -2;
                ++count;
            }
            if(v>1){
                double mid=.5*(lo+b);
                if(n>=36||!(mid>lo&&mid<b))return -3;
                stack[n++]=mid;
            }else{--n;lo=b;}
        }
        return count;
    }
    DX bool thickness(I C,I& k,I& z,I& A)const{
        const I one(1.);
        z=C*Z;
        if(C.a<=0.||!(m+z).nz()||!(sq(m)+z).nz())return false;
        I L=(m+z)*(sq(m)+z)/(sq(m)*sq(m-one));
        I h=L*(m+z)-sq(z)*z/sq(m);
        I g=-one-(one+z)*(m+z)/(m*(m-one));
        I t=C*sq(C);
        I ds=Sstar-t*S-h*B,dq=C*Qstar-t*Q-h*b-C*g;
        I denom=C*(m+z)*L;
        if(!denom.nz())return false;
        if(v.nz()&&v.minsq()>=Z.minsq())k=dq/(v*denom);
        else if(Z.nz())k=ds/(Z*denom);
        else return false;
        A=B+k*z;
        return k.valid()&&z.valid()&&A.valid();
    }
};
#ifdef __CUDACC__
extern "C" __global__ void sg_iso5(const double*T,const double*cat,const int*index,int count,
        int*status,int*divisions,double*box){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
#else
extern "C" void sg_iso5(const double*T,const double*cat,const int*index,int count,
        int*status,int*divisions,double*box){
    for(int j=0;j<count;j++){
#endif
        Matrix5 M;M.load(T,cat+3*index[2*j],cat+3*index[2*j+1]);
        I r[3];int cnt=M.isolate(T[6],r,divisions[j]);
        if(!(M.U.a>0.&&M.U.valid()))cnt=-4;
        status[j]=cnt;
        for(int k=0;k<cnt;k++){
            box[6*j+2*k]=r[k].a;box[6*j+2*k+1]=r[k].b;
        }
#ifndef __CUDACC__
    }
#endif
}

