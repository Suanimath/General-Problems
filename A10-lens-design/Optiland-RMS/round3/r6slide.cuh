// Hard d conjugate, flexible chromatic conjugates. All lengths in f.
// Keep x, y, T, air gap, t, V free. Solve z,w at d in every trial.
struct RSSlide{
    double original[8],weights[8];
    D static int var(int k){return k<2?k:k+2;}
    D void init(const double*geo){
        for(int i=0;i<8;i++){
            original[i]=geo[i];
            weights[i]=i<4?.35+.25*fabs(geo[i]):.008+.12*fabs(geo[i]);
        }
    }
    D bool restore(const FR&z,double*h)const{
        double m=z.g[1],n=z.g[4],r=m-1.,s=n-1.;
        double A=z.inv.alpha[1],B=z.inv.beta[1];
        double a=A+r*h[0]*B,b=B-h[4]*a/m,u=a-b*r*h[1],p=b-h[5]*u;
        if(!(fabs(h[7])>1.e-6&&fabs(p)>1.e-7&&h[4]>.017&&h[6]>.017&&h[5]>1.e-9))return false;
        double t=n*(p-h[7])/h[6];
        h[3]=(t-1.)/(s*h[7]);h[2]=(t-u)/(s*p);
        return fabs(h[2])<14.&&fabs(h[3])<14.;
    }
    // Exact change in both row entries of the system, including the
    // prefix and the real chromatic suffix. Match the d focal reference.
    __device__ __noinline__ double value(const FR&z,const double*s,const double*q,
                         double*h,double*res,double ridge)const{
        if(!restore(z,h))return 1.e80;
        double minv=0.;
        for(int w=0;w<3;w+=2){
            double m=z.g[w],n=z.g[3+w];
            FM f;
            if(!z.j)f.reset();
            else {f.lens(s,w,0,z.j-1);f.space(s[11+z.j]/FREF);}
            f.power((m-1.)*h[0]);f.space(h[4]/m);
            f.power((1.-m)*h[1]);f.space(h[5]);
            f.power((n-1.)*h[2]);f.space(h[6]/n);
            f.power((1.-n)*h[3]);
            double k=z.j==8?1.:q[9+w],l=k*(h[7]-q[6])+(z.j==8?0.:q[12+w]);
            double a=(k*f.a+l*f.c)-q[15+w],b=(k*f.b+l*f.d)-q[18+w];
            res[w]=.09*a;res[w+1]=.17*b;
            minv+=res[w]*res[w]+res[w+1]*res[w+1];
        }
        for(int i=0;i<8;i++){
            res[i+4]=ridge*(h[i]-original[i])/weights[i];
            minv+=res[i+4]*res[i+4];
        }
        return isfinite(minv)?minv:1.e80;
    }
    __device__ __noinline__ bool improve(FR&z,const double*s,const double*q,int count,double ridge,double&pivot,int&steps)const{
        steps=0;pivot=1.;
        double res[12];
        double y=value(z,s,q,z.geo,res,ridge);
        if(!(y<1.e25))return false;
        if(z.j!=8)for(int iter=0;iter<count;iter++){
            if(y<1.e-24)break;
            double J[6][12];
            #pragma unroll 1
            for(int j=0;j<6;++j){
                double h[8],p[12],n[12];int k=var(j);
                for(int i=0;i<8;i++)h[i]=z.geo[i];
                double e=2.e-5;
                if(k==5)e=fmin(e,.20*h[k]/weights[k]);
                h[k]+=weights[k]*e;
                if(!(value(z,s,q,h,p,ridge)<1.e25))return false;
                h[k]=z.geo[k]-weights[k]*e;
                if(!(value(z,s,q,h,n,ridge)<1.e25))return false;
                for(int i=0;i<12;i++)J[j][i]=(p[i]-n[i])/(2.*e);
            }
            double m[6][7]={},delta[6];
            #pragma unroll 1
            for(int i=0;i<6;i++)
                for(int j=0;j<7;j++)
                    for(int l=0;l<12;l++)
                        m[i][j]+=J[i][l]*(j==6?-res[l]:J[j][l]);
            double factor=1.,scale=0.;
            for(int i=0;i<6;i++)scale=fmax(scale,m[i][i]);
            if(!(scale>1.e-24))break;
            for(int i=0;i<6;i++)for(int j=0;j<7;j++)m[i][j]/=scale;
            if(!O6Suffix::solve(m,delta,pivot))break;
            for(int i=0;i<6;i++)if(fabs(delta[i])>1.)factor=fmin(factor,1./fabs(delta[i]));
            bool accept=false;
            for(int j=0;j<9;j++,factor*=.5){
                double h[8],p[12];
                for(int k=0;k<8;k++)h[k]=z.geo[k];
                for(int k=0;k<6;k++)h[var(k)]+=factor*weights[var(k)]*delta[k];
                double v=value(z,s,q,h,p,ridge);
                if(v<y){
                    accept=true;y=v;++steps;
                    for(int k=0;k<8;k++)z.geo[k]=h[k];
                    for(int k=0;k<12;k++)res[k]=p[k];
                    break;
                }
            }
            if(!accept)break;
        }
        z.post=z.geo[7]-q[6];
        return true;
    }
};

