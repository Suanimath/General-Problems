    // At fixed front element the two rear lens coordinates and the
    // air gap form a three-dimensional affine chart in the d focal plane.
    // H is the weighted Gram matrix in (1,L-k*g,Y,(k+Y)*g); here g
    // denotes the change of gap from the reference for this material.
    DHD void prism(const double*g,const double*target,const double H[4][4],bool joint,bool self){
        double g0=gap,B0=B,U=front(g[1]).c,k=m*g[4];
        double a=H[1][1],b=H[1][2],c=H[2][2],d=H[1][0],e=H[2][0];
        double D=fma(a,c,-b*b);
        if(!(D>0.))return;
        double x0=(b*e-c*d)/D,y0=(b*d-a*e)/D;
        if(!joint){add(x0,y0,g,target,self);return;}
        // Intercept and column slopes of (X,Y) conditional on the third variable Z.
        double al=H[1][3],be=H[2][3],p=(b*be-c*al)/D,q=(b*al-a*be)/D;
        double s=H[3][3]*(1.+AF_WEIGHT),L=s+p*al+q*be;
        double xg=-(H[3][0]+x0*al+y0*be)/L;
        double Y=y0+q*xg,h=xg/(k+Y);
        double high=AF_BOUND/f,low=AF_FLOOR/f;
        bool inside=L>1.e-14*s&&fabs(k+Y)>1.e-12&&h+g0>=low&&h+g0<=high;
        if(inside){
            gap=g0+h;B=B0+h*U;
            add(x0+p*xg+k*h,Y,g,target,self);
        }
        // Endpoint LS on a fixed affine section Z=h*(k+Y). These are
        // proposals and will be checked for actual imaging after recovery.
        if(!inside||AF_FACES){
          for(int j=0;j<2;j++){
            gap=j?high:low;h=gap-g0;B=B0+h*U;
            double a1=b+h*al,c1=c+2.*h*be+s*h*h;
            double d1=d+k*h*al,e1=e+h*H[3][0]+k*h*(be+h*s);
            double r=fma(a,c1,-a1*a1);
            if(!(r>1.e-14*a*c1))continue;
            double X=(a1*e1-d1*c1)/r,Y1=(d1*a1-a*e1)/r;
            add(X+k*h,Y1,g,target,self);
          }
        }
        gap=g0;B=B0;
    }
