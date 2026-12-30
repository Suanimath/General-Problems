// Analytic prediction through both interfaces; length scaled by unit-ray
// height B at surface 3. The meridional plane varies for every pupil point.
// Uses the angular momentum rotation, separately from the CUDA enclosure.
struct Last {
    J r,c,F,v,x,ib,a0,scale,xd;
    void init(const double*loc,const double*frame){
        r=variable(I(loc[0],loc[1]),0,frame);
        c=variable(I(loc[2],loc[3]),1,frame);
        F=variable(I(loc[4],loc[5]),2,frame);
        v=variable(I(loc[6],loc[7]),3,frame);
        ib=inv(height)*r;
        I q=glass2-I(1.);
        J e=(J(motion)+F)*inv(q)-c;
        J d=inv(glass2)*(J(motion)-q*c);
        x=e-d*v;
        a0=J(I(1.)+I(loc[8]))+e/F;
        scale=x*ib;xd=scale/F;
        if(scale.span().a<=0.)throw Invalid{};
    }
    Out ray(const In&s,I field){
        I m=s.eta;
        I p=s.l,q=s.m,w=s.w;
        J c0=J(p/motion)+ib*(s.X*w-height*p/motion);
        J c1=J(q/motion)+ib*(s.Y*w-height*q/motion);
        J ox=J(p)+c*c0,oy=J(q)+c*c1;
        I L=s.X*q-s.Y*p;
        J yz=L*ib*c;
        J S=ox*ox+oy*oy+yz*yz;
        J j=root(J(1.)-S),a=root(J(m*m)-S);
        J delta=J((m-I(1.))*(m+I(1.)))/(a+j);
        J h=c*(c0*c0+c1*c1)/(J(1.)-p*ox-q*oy+w*j);
        J coef=inv(w)*delta;
        J Bx=c0+coef*(c0+p*h),By=c1+coef*(c1+q*h);
        J px=ox-c*Bx,py=oy-c*By;
        J W=root(J(m*m)-px*px-py*py);
        J Ux=px-(v*px+x*Bx),Uy=py-(v*py+x*By);
        J zs=L*scale;
        J b=Ux*Ux+Uy*Uy+zs*zs;
        J inc=root(J(m*m)-b),out=root(J(1.)-b);
        I im=inv(m*m);
        J u=im*(b+inc*out),t=im*(out-inc);
        J X=u*px+t*(zs*py-W*Ux);
        J Y=u*py+t*(J(0.)-W*Uy-zs*px);
        J co=inv(root(J(1.)-X*X-Y*Y));
        return {(a0*X-Ux)*co,(a0*Y-Uy)*co-field*xd,X*co,Y*co};
    }
};

