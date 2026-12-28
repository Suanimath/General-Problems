// Coupled geometry and glass search by incidence moment inversion.
// Size filters intentionally allow slightly infeasible starts for correction.
HD double bfd6(const double *c,const double*d,double n,double m){
    double eta[5]={1.,n,1.,m,1.};
    double y=1.,u=0.;
    #pragma unroll
    for(int a=0;a<4;a++){
        u-=c[a]*(eta[a+1]-eta[a])*y;
        if(a<3)y+=d[a]*u/eta[a+1];
    }
    return -y/u;
}
HD void parameters(const double *r,int style,bool rev,double m,const double*known,
                   double&x,double&z,V2 &ax,V2 &mix){
    ax={0.,0.};mix={0.,0.};
    // Set x,z before solving; y and geometry are solved together.
    double X=rev?-.54:-.34,Z=rev?.43:-.04;
    x=-.15-.70*r[0];z=-.57+1.55*r[1];
    if(style==1){
        x=-3.5+5.4*r[0];z=-4.8+7.*r[1];
    }else if(style==2){
        x=X+.23*(r[0]-.5);z=Z+.61*(r[1]-.5);
    }else if(style==3){
        x=-2.7+4.1*r[0];z=0.;
    }else if(style==4){
        x=0.;z=-4.6+6.4*r[1];
    }else if(style==5){
        x=.0001+3.4*r[0]*r[0];z=-1.9+3.9*r[1];
    }else if(style==6){
        x=-2.2+2.2*r[0];z=-m*m-.04-5.*r[1];
    }else if(style==7){
        x=-1.8+2.*r[0];z=1.+6.*r[1];
    }else if(style==8){
        x=X+.75*(r[0]-.5);z=Z+1.1*(r[1]-.5);
        ax={known[0],known[1]};mix={known[2],known[3]};
    }else if(style==9){
        x=X+.06*(r[0]-.5);z=Z+.20*(r[1]-.5);
        ax={known[0],known[1]};mix={known[2],known[3]};
    }else if(style==10||style==11||style==12){
        if(style==11){x=-2.5+5.*r[0];z=-5.+8.*r[1];}
        if(style==12){x=-1.2+1.2*r[0];z=-.16+.36*r[1];}
        double s=(style==11?2.:1.);
        ax={s*.05*(r[2]-.5),s*2.5*(r[3]-.69)};
        mix={s*.05*(r[4]-.5),s*1.2*(r[5]-.53)};
    }else if(style==13){
        x=z=0.;
    }else if(style==14){
        x=-3.2+3.2*r[0];z=-1.9+4.1*r[1];
        ax={0.,-.7};mix={0.,-.26};
    }else if(style==15){
        x=-.16-.5*r[0];z=-.23+.49*r[1];
        ax={0.,-.6};mix={0.,-.25};
    }else if(style==16){
        x=-.31-.05*r[0];z=-.12+.12*r[1];
        ax={.004,-.6};mix={.007,-.25};
    }else if(style==17){
        x=-.15-.8*r[0];z=-.8+1.6*r[1];
        double ratio=1.9*(r[2]-.1);
        ax={0.,-.65*ratio};mix={0.,-.25*ratio};
    }else if(style<0){
        x=r[0];z=r[1];ax={r[2],r[3]};mix={r[4],r[5]};
    }
}
extern "C" __global__ void synth6(const double *G,const int* pair,const double* input,
        int count,int style,const double*known,const double*nodes,int*code,double*out){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    const double* N=G+3*pair[2*id],*M=G+3*pair[2*id+1];
    double n=N[1],m=M[1],q=(n-1.)*(M[0]-M[2])/((m-1.)*(N[0]-N[2]));
    bool rev=q>1.;
    double x,z;
    V2 ax,field;
    parameters(input+6*id,style,rev,m,known,x,z,ax,field);
    Chart6 stage;
    stage.fixed(n,m,q,x,z,ax,field);
    double pol[7],roots[6];
    stage.poly(pol);
    int Nroot=real6(pol,rev?-48.:1.e-7,rev?-1.e-7:48.,roots);
    #pragma unroll
    for(int j=0;j<6;j++)code[id*6+j]=0;
    for(int j=0;j<Nroot;j++){
        int h=id*6+j;
        double y=roots[j],r[14];
        code[h]=1;
        if(!stage.restore(y,r))continue;
        double a=r[0],b=r[1],A=r[2],t=r[7],g=r[8],u=r[9];
        code[h]=2;
        if(!(a>.005 && b>.005 && A>.548 && A<22. && t>.003 && u>.003 && g>=0.))continue;
        double phi=(m-1.)*(r[5]-r[6]+(m-1.)*u*r[5]*r[6]/m);
        code[h]=3;
        if(!(rev?phi<0.:phi>0.))continue;
        code[h]=4;
        double f=100.99995;
        double c[4]={r[3]/f,r[4]/f,r[5]/f,r[6]/f};
        double d[4]={t*f,g*f,u*f,A*f};
        double fc=bfd6(c,d,N[0],M[0])-bfd6(c,d,N[2],M[2]);
        if(!(fabs(fc)<.8))continue;
        bool front=c[0]>=0.;
        double cost,D,penalty,plain;
        code[h]=5;
        if(!profile3(N,M,c,d,front,nodes,4.,cost,D,penalty,plain))continue;
        // One bit per positive Seidel weight, in object -> sensor order.
        int sign=(x>0.?1:0)+(y>x/(n*n)?2:0)+(z>m*m*y?4:0)+(z<-m*m?8:0);
        code[h]=6+sign;
        double *v=out+21*h;
        v[0]=100.*c[0];v[1]=100.*c[1];v[2]=100.*c[2];v[3]=.1*d[0];v[4]=.1*d[1];v[5]=.1*d[2];
        v[6]=10.*D;v[7]=.5;v[8]=f-100.;v[9]=cost+1.6*fmax(0.,fabs(fc)-.1);
        v[10]=plain;v[11]=penalty;v[12]=fc;v[13]=x;v[14]=y;v[15]=z;
        v[16]=ax.a;v[17]=ax.b;v[18]=field.a;v[19]=field.b;v[20]=front?10.:0.;
    }
}
