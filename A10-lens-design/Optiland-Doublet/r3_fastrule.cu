    // Table columns are normalized pupil x,y, area weight and field id.
    // Each packet contains all fields of a wavelength. For an axial ray
    // choose q_y=0. This leaves its y component and all y derivatives zero.
    double first[8]={},second[8]={};
    for(int offset=0;offset<3*n;offset+=32){
        int j=offset+lane,wave=j/n;
        double x[9]={},y[9]={},w=0.;int fi=0;
        if(wave<3){
            const double*q=nodes+4*(j%n);
            fi=int(q[3]);w=q[2]/3.;
            double si=angles[2*fi],co=angles[2*fi+1];
            if(valid)valid=L.trace(g,wave,q,si,co,x,y,true,&r1,&r2);
            y[0]-=L.f*si;
        }
        #pragma unroll
        for(int a=0;a<8;a++){
            first[a]+=fi==1?w*y[a]:0.;
            second[a]+=fi==2?w*y[a]:0.;
            #pragma unroll
            for(int b=0;b<=a;b++)history[sub(a,b)]+=(w/3.)*(x[a]*x[b]+y[a]*y[b]);
        }
    }
    #pragma unroll
    for(int a=0;a<8;a++){
        first[a]=reduce(first[a]);
        second[a]=reduce(second[a]);
    }
    #pragma unroll
    for(int a=0;a<8;a++){
        #pragma unroll
        for(int b=0;b<=a;b++)history[sub(a,b)]-=(first[a]*first[b]+second[a]*second[b])/96.;
    }

