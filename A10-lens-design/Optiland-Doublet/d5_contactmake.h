        // Optical coefficients for the all-wavelength Gaussian tensors.
        for(int k0=0;k0<3;k0++){
            const I N(F[k0]),M(G[k0]);
            const I d=(N-n)/(L.s*N),q=(N-one)/L.s;
            I P=(M-one)*c[2],Q=-(M-one)*c[3],tim=dist[2]/M;
            I lin=one-d*w;
            H2[k0]=H-d*(one-H);
            U2[k0]=q*X*lin;
            B3[k0]=q*(B*lin+d*(W-one/q));
            V2[k0]=v+d*r;
            C2[k0]=one+n*r/L.s;
            J2[k0]=X*(N*lin+w/r)/L.s;
            const I tun=(one-dist[0]*c[0])/N;
            dh2[k0]=tun;
            du2[k0]=(N-one)*c[1]*tun-c[0];
            dh3[k0]=tun+g*du2[k0];
            du3[k0]=du2[k0]-P*dh3[k0];
            I bg=b+d*(g*r-L.s*h);
            b3[k0]=bg;
            I a4=A*power0[k0]+image0[k0];
            I z3=Q*a4-power0[k0];
            b4[k0]=tim*V2[k0]+(one-tim*P)*bg;
            a4_[k0]=a4;u4_[k0]=z3;
            v4_[k0]=V2[k0]-P*bg;
            // det=1 for the actual colour, including the defocus A
            // from the rear vertex. Recenter before accumulating fields.
            dd[k0]=v4_[k0]-Q*b4[k0];
            if(!power0[k0].nz())return false;
            db[k0]=(one-power0[k0]-image0[k0]*dd[k0])/power0[k0];
            if(k0==1){db[k0]=I(0.);dd[k0]=D;u4_[k0]=Z;}
        }
