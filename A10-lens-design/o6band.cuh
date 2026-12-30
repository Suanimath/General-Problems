// Normalized coordinates (height/f, n*angle). Caller provides the first
// column through the prefix and the requested last height/momentum. All
// three prefix and suffix matrices may differ. Clear denominators as each
// inner interface is visited: no pole evaluation during interpolation.
struct O6Window {
    Q4V H[3],V[3],suffix[3],target;
    double a[3],b[3],t,g,s,A,C,lo,span,bot,height;
    __device__ void set(const double*spec,double T,double gap,double T2){
        for(int k=0;k<3;k++){a[k]=spec[k];b[k]=spec[k+3];}
        t=T/a[1];g=gap;s=T2/b[1];
    }
    __device__ Q4V coord(Q4V x)const{return {lo+x.x*span,bot+x.y*height};}
    __device__ void geo(Q4V x,double*c)const{
        double u=x.x,r=x.y,v=u+g*r,P=H[1].x;
        double p=(u-P)/t,q=(A-v)/s;
        c[0]=(V[1].x-p)/(P*(a[1]-1.));
        c[1]=(p-r)/(u*(1.-a[1]));
        c[2]=(r-q)/(v*(b[1]-1.));
        c[3]=(q-C)/(A*(1.-b[1]));
    }
    __device__ Q4V cleared(Q4V x,int w)const{
        double u=x.x,r=x.y,v=u+g*r,P=H[1].x;
        double p=(u-P)/t,q=(A-v)/s;
        double ca=(a[w]-1.)/(a[1]-1.),cb=(b[w]-1.)/(b[1]-1.);
        Q4V y=H[w],l=V[w];
        l=l-y*(ca*(V[1].x-p)/P);
        y=y+l*(t*a[1]/a[w]);
        l=l*u-y*(ca*(p-r));
        y=y*u+l*g;
        l=l*v-y*(cb*(r-q));
        y=y*v+l*(s*b[1]/b[w]);
        l=l-y*(cb*(q-C)/A);
        return y*suffix[w].x+l*suffix[w].y;
    }
    __device__ Q4V eval(Q4V x)const{
        return cleared(x,0)-cleared(x,2)-target*(x.x*(x.x+g*x.y));
    }
    __device__ Q4V direct(const double*c,int w)const{
        Q4V y=H[w],l=V[w];
        l=l-y*((a[w]-1.)*c[0]);y=y+l*(t*a[1]/a[w]);
        l=l-y*((1.-a[w])*c[1]);y=y+l*g;
        l=l-y*((b[w]-1.)*c[2]);y=y+l*(s*b[1]/b[w]);
        l=l-y*((1.-b[w])*c[3]);
        return y*suffix[w].x+l*suffix[w].y;
    }
    __device__ __noinline__ int solve(Q4V*uv,int&boxes,int&cut,double&err)const{
        Q4Patch m;
        for(int i=0;i<20;i++)m.c[i]=eval(coord({(i/4)*.25,(i%4)/3.}));
        m.convert();
        Q4V f={.31692,.72881},x=coord(f),p,q;
        Q4V exact=eval(x);
        err=(m.evaluate(f.x,f.y,p,q)-exact).norm()/(1.+exact.norm());
        if(!(err<1.e-8))return 0;
        int n=m.roots(uv,boxes,cut);
        for(int i=0;i<n;i++)uv[i]=coord(uv[i]);
        return n;
    }
};
