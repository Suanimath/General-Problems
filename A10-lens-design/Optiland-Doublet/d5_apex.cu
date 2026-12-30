// Inverse of two output directions, normalised by the d-line f.
// Each thread draws an incident direction in the two glasses and chooses
// the point on the rear sphere angular-response relation, no paraxial
// approximation for the second ray. Metadata holds h, epsilon, delta, colour.
D5 double bend5(double p,double n,double m,double k){
    // Rotation by asin(k/m) - asin(k/n). Normal components must be positive.
    double u=sqrt(n*n-k*k),v=sqrt(m*m-k*k),w=sqrt(n*n-p*p);
    return ((k*k+u*v)*p+(u-v)*k*w)/(n*n);
}
D5 double k5(double p,double n,double y,double m){
    double w=sqrt(n*n-p*p),u=sqrt(m*m-y*y);
    if(w*u+p*y<min(n,m)*min(n,m))return 1.e30;
    return (w*y-p*u)/copysign(sqrt((p-y)*(p-y)+(w-u)*(w-u)),n-m);
}
D5 bool two5(double n,double m,double fn,double fm,double x,double y,double z,double t,
             double w,double eps,double delta,double*r){
    double c1=-x/(n-1.),a=1.+x*t/n;
    double c2=(y-x)/((n-1.)*a),k1=w*c1;
    if(!(a>.01&&fabs(k1)<1.&&fabs(x)>1.e-8))return false;
    double p1=bend5(0.,1.,fn,k1),k2=p1+c2*((k1-p1)/c1+t*p1);
    if(!(fabs(k2)<1.))return false;
    double p2=bend5(p1,fn,1.,k2);
    double p4=-w*(1.+eps),k4=(m+z)/(m-1.)*p4+w*delta;
    if(!(fabs(p4)<1.&&fabs(k4)<1.))return false;
    double p3=bend5(p4,1.,fm,k4),k3=k5(p2,1.,p3,fm);
    if(!(fabs(k3)<1.))return false;
    double J2=(n*y-x)/(n-1),J3=(m*y-z)/(m-1),J4=-(m+z)/(m-1);
    double R=(k2-p2)/c2;
    double det=a*p2-y*R;
    if(fabs(det)<1.e-14)return false;
    double c3=(J3*p2-y*k3)/det,q3=(a*k3-R*J3)/det;
    double g=(q3-1.)/c3,b=a+y*g;
    if(!(b>.01&&b<50.))return false;
    R=(k3-p3)/c3;
    det=m*b*p3-z*R;
    if(fabs(det)<1.e-14)return false;
    double c4=(J4*p3-z*k4)/det,q4=(m*b*k4-R*J4)/det,d=(q4-1.)/c4;
    double A=b+z*d/m;
    if(!(A>.01&&A<50.&&fabs(c3*(m-1.)*b-y+z)<1.e-7&&fabs(c4*(m-1)*A+z+1)<1.e-7))return false;
    r[0]=z;r[1]=t/n;r[2]=g;r[3]=d/m;r[4]=a;r[5]=b;r[6]=A;
    return true;
}

