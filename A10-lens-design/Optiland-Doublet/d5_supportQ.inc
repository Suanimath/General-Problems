        // f in [99,101] => 1/101 - Phi <= 0. Use the exact power
        // polynomial instead of a reciprocal of that polynomial.
        Aff H(1.),V(0.);
        for(int j=0;j<4;j++){
            V=V-(lens.n[1][j+1]-lens.n[1][j])*(lens.c[j]*H);
            if(j<3)H=H+inv(lens.n[1][j+1])*(lens.d[j]*V);
        }
        Aff violation=V+Aff(inv(I(101.)));
        // For any common sensor position and any field centroids,
        // the squared error dominates 2 <U-b V,X> - ||U-b V||^2.
        Aff tangent=scale*(I(2.)*s-Aff(uu)+(I(2.)*uv)*b-vv*square(b));
        double w=0.,d=0.;
        for(int j=0;j<nvar;j++){
            double p=violation.a[j].a;
            d+=p*p;w-=p*tangent.a[j].a;
        }
        // This fit need not be accurate for validity. Every finite
        // nonnegative multiplier gives a valid lower bound.
        double mu=d>0.?max(0.,w/d):0.;
        Aff L=tangent+I(mu)*violation;
        for(I z:{I(mu),violation.range(),tangent.range(),L.c,L.lin(),L.quad(),L.r,L.range()})dump(z);
        for(auto u:L.h)dump(u);
        for(auto u:L.a)dump(u);
