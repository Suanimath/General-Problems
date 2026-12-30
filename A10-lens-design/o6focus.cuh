// Correct a d-conjugate row seed for the actual chromatic shear of its
// suffix. Unit of length is f. Unknowns per update are six of the eight
// entries in geo: four signed spherical curvatures, t1, gap, t2, post.
// The terminal post is from the last vertex to the virtual d plane.
// At a true terminal pair all shears vanish.
struct O6Suffix {
    double du[3],dv[3],shear[3]; // change in alpha,beta at tau=1
    __device__ void set(int w,double b,double c,double d){
        shear[w]=b;du[w]=b*c;dv[w]=b*d;
    }
    // family 0,3 = fixed X and gap; 1 = fixed T and gap; 2 = fixed X,T
    __device__ static int variable(int c,int family){
        return c==0?(family==1?0:(family==2?5:4)):(c<4?c:c+2);
    }
    // Unscaled equations, written in reverse row order rather than by
    // subtracting two images close to focus. Rows and gap are dimensionless.
    __device__ __noinline__ double compute(const double*alpha,const double*beta,const double*glass,int family,
                                  const double*h,double frac,double J[6][7])const{
        double norm=0.;
        #pragma unroll 1
        for(int i=0;i<3;++i){
            const double x=h[0],y=h[1],z=h[2],w=h[3],T=h[4],g=h[5],t=h[6],V=h[7]+frac*shear[i];
            double m=glass[i],n=glass[3+i],r=m-1.,s=n-1.;
            double B=beta[i]+frac*dv[i],A=alpha[i]+frac*du[i];
            double a=A+r*x*B,b=B-T*a/m,u=a-b*r*y,p=b-g*u;
            double e=1.+s*V*w;
            double R=u+s*z*p-e,S=p-V-t*e/n;
            if(!isfinite(R+S))return 1.e50;
            norm=fmax(norm,fmax(fabs(R),fabs(S)));
            if(!J)continue;
            J[2*i][6]=-R;J[2*i+1][6]=-S;
            #pragma unroll
            for(int col=0;col<6;col++){
                int j=variable(col,family);
                double da=j==0?r*B:0.,db=-(T*da+(j==4?a:0.))/m;
                double dU=da-r*(y*db+(j==1?b:0.)),dp=db-g*dU-(j==5?u:0.);
                double de=s*((j==7?w:0.)+(j==3?V:0.));
                J[2*i][col]=dU+s*(z*dp+(j==2?p:0.))-de;
                J[2*i+1][col]=dp-(j==7?1.:0.)-((j==6?e:0.)+t*de)/n;
            }
        }
        return norm;
    }
    __device__ static bool solve(double a[6][7],double*x,double&minimum){
        #pragma unroll 1
        for(int col=0;col<6;col++){
            int k=col;
            for(int i=col+1;i<6;i++)if(fabs(a[i][col])>fabs(a[k][col]))k=i;
            if(!(fabs(a[k][col])>2.e-14))return false;
            minimum=fmin(minimum,fabs(a[k][col]));
            if(k!=col)for(int j=col;j<=6;j++){
                double v=a[col][j];a[col][j]=a[k][j];a[k][j]=v;
            }
            for(int i=col+1;i<6;i++){
                double p=a[i][col]/a[col][col];
                for(int j=col+1;j<=6;j++)a[i][j]-=p*a[col][j];
            }
        }
        for(int i=5;i>=0;i--){
            double w=a[i][6];for(int j=i+1;j<6;j++)w-=a[i][j]*x[j];
            x[i]=w/a[i][i];
        }
        return true;
    }
    __device__ __noinline__ bool correct(const double*alpha,const double*beta,
                const double*glass,int family,double*geo,int count,double&minpivot,int&steps)const{
        minpivot=1.;steps=0;
        #pragma unroll 1
        for(int node=1;node<=count;node++){
            double frac=double(node)/count;
            #pragma unroll 1
            for(int st=0;st<7;st++){
                double J[6][7],step[6],trial[8];
                double val=compute(alpha,beta,glass,family,geo,frac,J);
                if(val<1.e-13)break;
                if(!solve(J,step,minpivot))return false;
                bool ok=false;
                ++steps;
                for(int l=0;l<6;l++){
                    for(int i=0;i<8;i++)trial[i]=geo[i];
                    for(int i=0;i<6;i++)trial[variable(i,family)]+=step[i]/double(1<<l);
                    if(compute(alpha,beta,glass,family,trial,frac,nullptr)<val){
                        for(int i=0;i<8;i++)geo[i]=trial[i];
                        ok=true;break;
                    }
                }
                if(!ok)return false;
            }
            if(compute(alpha,beta,glass,family,geo,frac,nullptr)>2.e-9)return false;
        }
        return true;
    }
};

