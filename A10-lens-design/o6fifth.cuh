// Quintic in E4 thickness and cubic in the air momentum. Include
// o6quarter.cuh first for Q4V. The fifth power is due to the movable
// propagation following E5 when the preceding length changes.
#define O6D __device__ __forceinline__
#define O6N __device__ __noinline__
struct Q5Patch {
    Q4V c[24];
    O6D static void invert(Q4V*q,int d){
        Q4V a=q[0],b=q[d],x=q[2*d],y=q[3*d];
        q[d]=b*3.-x*1.5-a*(5./6.)+y*(1./3.);
        q[2*d]=x*3.-b*1.5-y*(5./6.)+a*(1./3.);
    }

    O6D void convert(){
        for(int i=0;i<6;i++)invert(c+i*4,1);
        for(int i=0;i<4;i++){
            Q4V*p=c+i;
            Q4V a=p[4]*3125.-p[0]*1024.-p[20],b=p[8]*3125.-p[0]*243.-p[20]*32.;
            Q4V d=p[16]*3125.-p[20]*1024.-p[0],e=p[12]*3125.-p[20]*243.-p[0]*32.;
            Q4V h=((a+d)*1800.-(b+e)*800.)*(1./1500000.);
            Q4V j=((b+e)*1300.-(a+d)*1050.)*(1./1500000.);
            Q4V t=((a-d)*360.-(b-e)*480.)*(1./180000.);
            Q4V u=((b-e)*1260.-(a-d)*570.)*(1./180000.);
            p[4]=(h+t)*.5;p[16]=(h-t)*.5;
            p[8]=(j+u)*.5;p[12]=(j-u)*.5;
        }
    }
    O6D static Q4V cubic(const Q4V*p,int d,double t,Q4V&der){
        double r=1.-t;
        Q4V a=p[0]*(r*r)+p[d]*(2.*r*t)+p[2*d]*(t*t);
        Q4V b=p[d]*(r*r)+p[2*d]*(2.*r*t)+p[3*d]*(t*t);
        der=(b-a)*3.;
        return a*r+b*t;
    }
    O6D static Q4V quartic(const Q4V*p,int d,double t,Q4V&der){
        Q4V e;
        Q4V a=cubic(p,d,t,e),b=cubic(p+d,d,t,e);
        der=(b-a)*4.;
        return a*(1.-t)+b*t;
    }

    O6D static Q4V fifth(const Q4V*p,int d,double t,Q4V&der){
        Q4V e;
        Q4V a=quartic(p,d,t,e),b=quartic(p+d,d,t,e);
        der=(b-a)*5.;
        return a*(1.-t)+b*t;
    }
    O6D Q4V evaluate(double u,double v,Q4V&du,Q4V&dv)const{
        Q4V t[6],s[6],z;
        for(int i=0;i<6;i++)t[i]=cubic(c+4*i,1,v,s[i]);
        dv=fifth(s,1,u,z);
        return fifth(t,1,u,du);
    }
    O6D static void slice(const Q4V*q,int d,Q4V*p,double x,double h){
        Q4V a,b;p[0]=cubic(q,d,x,a);p[3*d]=cubic(q,d,x+h,b);
        p[d]=p[0]+a*(h/3.);p[2*d]=p[3*d]-b*(h/3.);
    }

    O6D static void restrict5(const Q4V*q,Q4V*p,double x,double h){
        Q4V a,b,d;
        p[0]=fifth(q,4,x,a);p[20]=fifth(q,4,x+h,b);
        p[4]=p[0]+a*(h*.2);p[16]=p[20]-b*(h*.2);
        Q4V s=fifth(q,4,x+h/3.,d)*243.-p[0]*32.-p[4]*80.-p[16]*10.-p[20];
        Q4V t=fifth(q,4,x+h*(2./3.),d)*243.-p[20]*32.-p[16]*80.-p[4]*10.-p[0];
        p[8]=(s*2.-t)*(1./120.);p[12]=(t*2.-s)*(1./120.);
    }
    // Test zero in the projections of a Bernstein hull on row axes
    // and on the two normals to the locally predicted image of the box.
    O6N bool inside(double x,double y,double h,double k)const{
        Q4V t[24],q[24];
        for(int i=0;i<4;i++)restrict5(c+i,t+i,x,h);
        for(int i=0;i<6;i++)slice(t+4*i,1,q+4*i,y,k);
        Q4V a=q[23]+q[20]-q[3]-q[0],b=q[23]+q[3]-q[20]-q[0];
        int mask=255;
        double e=3.e-13,ea=e*a.norm(),eb=e*b.norm();
        for(int i=0;i<24;i++){
            Q4V z=q[i];
            double r=z.det(a),s=z.det(b);
            mask&=(z.x>e)+2*(z.x<-e)+4*(z.y>e)+8*(z.y<-e)+
                  16*(r>ea)+32*(r<-ea)+64*(s>eb)+128*(s<-eb);
            if(!mask)return true;
        }
        return !mask;
    }
    O6N bool newton(double&u,double&v)const{
        for(int j=0;j<10;j++){
            Q4V a,b,z=evaluate(u,v,a,b);
            if(z.norm()<5.e-14)return true;
            double h=a.det(b);
            if(fabs(h)<1.e-17)return false;
            u-=z.det(b)/h;v-=a.det(z)/h;
            if(!(u>-.06&&u<1.06&&v>-.06&&v<1.06))return false;
        }
        return false;
    }
    O6N int roots(Q4V*r,int&visits,int&cut)const{
        int stack[24],n=1,num=0;
        stack[0]=1;
        while(n>0&&visits<160){
            ++visits;
            int id=stack[--n],depth=31-__clz((unsigned)id);
            double x=0.,y=0.,h=1.,k=1.;
            for(int i=1;i<=depth;i++){
                int b=(id>>(depth-i))&1;
                if(i&1){h*=.5;x+=h*b;}else{k*=.5;y+=k*b;}
            }
            if(!inside(x,y,h,k))continue;
            if(depth<14){stack[n++]=id*2+1;stack[n++]=id*2;continue;}
            double u=x+h*.5,v=y+k*.5;
            if(!newton(u,v)||u<0.||u>1.||v<0.||v>1.)continue;
            bool duplicate=false;
            Q4V s={u,v};
            for(int i=0;i<num;i++)duplicate|=(r[i]-s).norm()<1.e-7;
            if(!duplicate){if(num<12)r[num++]=s;else ++cut;}
        }
        if(n)++cut;
        return num;
    }
};

#undef O6D
#undef O6N

