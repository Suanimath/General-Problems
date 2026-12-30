// One mandatory, individual, unreduced off-axis ray suffices to rule
// out total transmission. Returns zero for any undecidable ray as well
// as for any ray which does not disprove feasibility. First surface is
// preceded by a plane aperture at the same vertex.
DX int impossible5(const Frame5& g,const I sine,const I cosine,int k,Jet5 iF,const double* node,I& bound){
    const I one(1.);using R=Jet5;
    R X=I(6.25)*loadI(node)*iF*cosine;
    R Y=I(6.25)*loadI(node+2)*iF*cosine;
    R U=I(0.),V=I(0.),old=I(0.);
    R am=I(6.25)*loadI(node)*iF*sine;
    for(int j=0;j<4;j++){
        I n0(j<2?g.F[1]:g.G[1]),N(j<2?g.F[k]:g.G[k]);
        I nd=j&1?n0:one,n=j&1?N:one,m=j&1?one:N;
        I chi=(N-n0)/(n0-one);
        R lx=nd*(g.a[j]*X+g.b[j]*U);
        R ly=nd*(g.a[j]*Y+g.b[j]*(sine+V));
        R px=g.u[j]*X+g.v[j]*U;
        R py=g.u[j]*Y+g.v[j]*(sine+V);
        R jx=px+g.c[j]*lx,jy=py+g.c[j]*ly;
        R pp=jetSqr5(px)+jetSqr5(py),rr=jetSqr5(jx)+jetSqr5(jy)+sq(g.c[j])*jetSqr5(am);
        R iw=sq(n)-rr,ow=sq(m)-rr,ww=sq(n)-pp;
        bound=span5(iw);
        if(bound.valid()&&bound.b<0.)return 10+j;
        bound=span5(ow);
        if(bound.valid()&&bound.b<0.)return 20+j;
        bound=span5(ww);
        if(bound.valid()&&bound.b<0.)return 30+j;
        if(!(span5(iw).a>0.&&span5(ow).a>0.&&span5(ww).a>0.))return 0;
        R ga=jsqrt5(iw),gb=jsqrt5(ow),w=jsqrt5(ww);
        R den=sq(n)-(jx*px+jy*py)+w*ga;
        if(!(span5(den).a>0.))return 0;
        R sag=g.c[j]*(jetSqr5(lx)+jetSqr5(ly))/den;
        bound=span5(one-g.c[j]*sag);
        if(bound.valid()&&bound.b<0.)return 40+j;
        if(!(bound.a>0.))return 0;
        bound=span5((j?g.dist[j-1]:I(0.))+sag-old);
        if(bound.valid()&&bound.b<0.)return 50+j;
        old=sag;
        // Surface j and the other face of the same lens share the blank.
        R radial2=(jetSqr5(lx+sag*px)+jetSqr5(ly+sag*py))/ww;
        bound=span5(one-sq(g.c[j^1])*radial2);
        if(bound.valid()&&bound.b<0.)return 60+j;
        R C=nd*(one+chi)*(one+(N+one)/(ga+gb))/((n+ga)*(m+gb));
        R coeff=(chi+pp/(n+w)+C*rr)/w;
        R rx=coeff*lx+(one+coeff)*sag*px;
        R ry=coeff*ly+(one+coeff)*sag*py;
        X=X-g.et[j]*rx;Y=Y-g.et[j]*ry;
        U=U+g.om[j]*rx;V=V+g.om[j]*ry;
    }
    R px=g.D*U-X,py=g.D*(sine+V)-Y;
    bound=span5(one-jetSqr5(px)-jetSqr5(py));
    return bound.valid()&&bound.b<0.?34:0;
}
extern "C" void witness5(const double*T,const double*cat,const int*pairs,const double*ang,const double*nodes,
                       int np,int count,const double*par,const double*prev,double*out){
    for(int i=0;i<count;i++){
        const double *F=cat+3*pairs[2*i],*G=cat+3*pairs[2*i+1];
        Frame5 g;Matrix5 M;M.load(T,F,G);
        if(!g.make(M,loadI(prev+2*i),F,G))continue;
        Jet5 IF=makejet5(inverse(loadI(par+2*i)));double*row=out+6*i;
        for(int l=0;l<np&&row[0]==0.;l++){
            for(int h=2;h>=1&&row[0]==0.;h--)for(int k=0;k<3;k++){
                I b;
                int r=impossible5(g,loadI(ang+4*h),loadI(ang+4*h+2),k,IF,nodes+6*l,b);
                if(r){
                    row[0]=r;row[1]=h;row[2]=k;row[3]=l;row[4]=b.a;row[5]=b.b;break;
                }
            }
        }
    }
}
