// Include inside Conic. For exact affine Gram M and any real vector a,
// (t-a)'M(t-a) <= beta^2 - (2a'Mt - a'Ma).
// The two optical strips and the current box give a certified lower
// bound on the last parenthesis. No inverse used below needs validation.
    __device__ bool sharpen(AxisBox& f,double rhs[5][5],double weights[2]){
        if(!(rhs[0][0]>0.))return true;
        double a[5];
        for(int k=0;k<5;k++){
            a[k]=rhs[0][k]/rhs[0][0];
            if(!isfinite(a[k]))return true;
        }
        I u[5],base;
        for(int k=0;k<5;k++){
            for(int i=0;i<5;i++)u[k]=u[k]+I(a[i])*entry(i,k);
            base=base-I(a[k])*u[k];
        }
        for(int k=0;k<2;k++){
            double v=0.;
            for(int j=0;j<5;j++)v+=a[j]*midx(eq[k].q[j]);
            I b(v*weights[k]);
            if(!b.valid())return true;
            for(int j=0;j<5;j++)u[j]=u[j]+b*eq[k].q[j];
            u[0]=u[0]-I(hiabs(b))*I(eq[k].tol.b);
        }
        I support=u[0];
        for(int i=1;i<5;i++)support=support+u[i]*f.zone[i-1];
        I cut=base+I(2.)*support;
        if(!cut.valid()||cut.a<=0.)return true;
        I slack=sq(limit)-I(cut.a);
        if(!slack.valid())return true;
        if(slack.b<0.)return false;
        I rad(__dsqrt_ru(slack.b));
        // After projection away from the scaled detector coordinate,
        // this same bound holds for its distance to the best projection.
        limit=I(fmin(limit.b,rad.b));
        for(int j=1;j<5;j++){
            Equation e;I norm,shift;
            double w[5];
            for(int k=0;k<5;k++)w[k]=rhs[j][k]-rhs[j][0]*a[k];
            for(int k=0;k<5;k++){
                I b;
                for(int i=0;i<5;i++)b=b+I(w[i])*entry(i,k);
                e.q[k]=b;norm=norm+I(w[k])*b;
                shift=shift+I(a[k])*b;
            }
            if(!norm.valid()||norm.b<0.)continue;
            I t=I(__dsqrt_ru(norm.b))*limit;
            for(int k=0;k<2;k++){
                double v=0.;
                for(int i=0;i<5;i++)v+=midx(eq[k].q[i])*w[i];
                I z(v*weights[k]);
                for(int i=0;i<5;i++)e.q[i]=e.q[i]+eq[k].q[i]*z;
                t=t+I(hiabs(z))*I(eq[k].tol.b);
            }
            e.q[0]=e.q[0]-shift;
            e.tol=sym(t);
            bool ok=e.tol.valid();
            for(int k=0;k<5;k++)ok=ok&&e.q[k].valid();
            if(!ok)continue;
            I z=e.q[0];
            for(int k=1;k<5;k++)z=z+e.q[k]*f.zone[k-1];
            if(!compatible(z,e.tol)||!e.cut(f))return false;
        }
        return true;
    }

