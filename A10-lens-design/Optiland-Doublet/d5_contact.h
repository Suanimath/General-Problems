// Combined exact spherical refraction at the two faces bounding air.
// No division by the gap, the curvature difference or index mismatch.
// X,P,p and every j are divided by a common amplitude, e its square.
template<class R> struct Vec5{
    R a,b;
    DX Vec5():a(I(0.)),b(I(0.)){}
    DX Vec5(R A,R B):a(A),b(B){}
};
template<class R> DX Vec5<R> operator+(Vec5<R> x,Vec5<R> y){return Vec5<R>(x.a+y.a,x.b+y.b);}
template<class R> DX Vec5<R> operator-(Vec5<R> x,Vec5<R> y){return Vec5<R>(x.a-y.a,x.b-y.b);}
template<class R> DX Vec5<R> operator-(Vec5<R> x){return Vec5<R>(-x.a,-x.b);}
template<class R,class T> DX Vec5<R> operator*(T a,Vec5<R> x){return Vec5<R>(a*x.a,a*x.b);}
template<class R,class T> DX Vec5<R> operator/(Vec5<R> x,T a){return Vec5<R>(x.a/a,x.b/a);}
template<class R> DX R length25(Vec5<R> x){return jetSqr5(x.a)+jetSqr5(x.b);}
template<class R> DX R inner5(Vec5<R> x,Vec5<R> y){return x.a*y.a+x.b*y.b;}
template<class R> DX bool pos5(R x){return span5(x).a>0.;}
template<class R> DX R offset5(I n,I m,R a,R b,R T){
    // sqrt(m^2-T) - sqrt(n^2-T) - m + n
    return T*(m-n)*(I(1.)+(m+n)/(a+b))/((m+b)*(n+a));
}
template<class R> DFRAME bool contact5(const Frame5& g,int k,Vec5<R> X,Vec5<R> S,R am,R e,
               Vec5<R>& image,Vec5<R>& p,R& wr){
    using V=Vec5<R>;
    const I o(1.),N(g.F[k]),M(g.G[k]),c1=g.c[0],c2=g.c[1],c3=g.c[2],c4=g.c[3];
    const I gap=g.dist[1],dc=c3-c2,tm=g.dist[2]/M,Q=-(M-o)*c4;
    R a2=jetSqr5(am);
    // First face
    V j1=S+c1*X;
    R t1=e*length25(S),s1=e*(length25(j1)+sq(c1)*a2);
    if(!(pos5(o-s1)&&pos5(sq(N)-s1)&&pos5(o-t1)))return false;
    R u=jsqrt5(o-s1),v=jsqrt5(sq(N)-s1),w=jsqrt5(o-t1);
    R den=o-e*inner5(S,j1)+w*u;
    if(!pos5(den))return false;
    R z=e*c1*length25(X)/den;
    if(!pos5(o-c1*z))return false;
    V dx=((t1/(o+w))*X+z*S)/w;
    V R1=offset5(o,N,u,v,s1)*X+(sq(N)-o)/(u+v)*dx;
    V p1=S-(N-o)*c1*X-c1*R1;
    V y2=g.H2[k]*X+g.dist[0]/N*S+g.dh2[k]*R1;
    V j2=g.J2[k]*X+g.C2[k]*S+(N*c2*g.dh2[k]-c1)*R1;
    // Exit from N into air
    R t2=e*length25(p1),s2=e*(length25(j2)+sq(c2)*a2);
    if(!(pos5(o-s2)&&pos5(sq(N)-t2)&&pos5(sq(N)-s2)))return false;
    R n2=jsqrt5(sq(N)-s2),f2=jsqrt5(o-s2),w1=jsqrt5(sq(N)-t2);
    R den2=sq(N)-e*inner5(j2,p1)+w1*n2;
    if(!pos5(den2))return false;
    R z2=c2*sq(N)*e*length25(y2)/den2;
    if(!pos5(o-c2*z2))return false;
    V dy2=((t2/(N+w1))*y2+z2*p1)/w1;
    V R2=offset5(N,o,n2,f2,s2)*y2+(o-sq(N))/(n2+f2)*dy2;
    V p2=g.U2[k]*X+g.V2[k]*S+g.du2[k]*R1-c2*R2;
    V y2a=y2+R2;
    R t3=e*length25(p2);
    if(!pos5(o-t3))return false;
    R w2=jsqrt5(o-t3);
    // New incoming incidence, accounting for the common normal if the
    // gap and curvature difference vanish. The angular momentum term
    // in Delta S is essential on skew rays.
    V dj=dc*y2a+c3*gap*p2;
    V j3=(g.U2[k]+c3*g.B3[k])*X+(g.V2[k]+c3*g.b3[k])*S+
         (g.du2[k]+c3*g.dh3[k])*R1+(dc-c3*gap*c2)*R2;
    R s3=e*(length25(j3)+sq(c3)*a2);
    if(!(pos5(o-s3)&&pos5(sq(M)-s3)))return false;
    R ds=e*(inner5(j2+j3,dj)+dc*(c2+c3)*a2);
    R m2=jsqrt5(sq(M)-s2),f3=jsqrt5(o-s3),m3=jsqrt5(sq(M)-s3);
    R d3=(sq(M)-o)/(m3+f3);
    R E=offset5(N,M,n2,m2,s2)+ds*(sq(M)-o)*(I(1.)/(m3+f3)+I(1.)/(m2+f2))/((m3+m2)*(f3+f2));
    V Y=y2+dy2;
    R Bp=e*inner5(Y,p2)+w2*z2;
    R den3=f2+f3-dc*Bp+c3*gap*w2;
    if(!pos5(den3))return false;
    R ell=(dc*(e*length25(Y)+jetSqr5(z2))+
            gap*(s2/(o+f2)+s3/(o+f3)+dc*Bp-I(2.)*c3*z2+c3*gap*t3/(o+w2)))/den3;
    // ell is air flight minus the axial gap.
    V R23=E*Y+(M-N)*dy2+(d3*ell+gap*offset5(o,M,f3,m3,s3))*p2-(M-o)*gap*c2*R2;
    V dp3=g.du3[k]*R1-c3*R23+dc*R2;
    V dy3=g.dh3[k]*R1+(R23-gap*c2*R2)/M;
    V dy4=dy3+tm*dp3;
    V y4=g.a4_[k]*X+g.b4[k]*S+dy4;
    V p3=g.u4_[k]*X+g.v4_[k]*S+dp3;
    V j4=(g.u4_[k]+c4*M*g.a4_[k])*X+(g.v4_[k]+c4*M*g.b4[k])*S+dp3+c4*M*dy4;
    R t4=e*length25(p3),s4=e*(length25(j4)+sq(c4)*a2);
    if(!(pos5(o-s4)&&pos5(sq(M)-t4)&&pos5(sq(M)-s4)))return false;
    R w3=jsqrt5(sq(M)-t4),f4=jsqrt5(o-s4),m4=jsqrt5(sq(M)-s4);
    R den4=sq(M)-e*inner5(j4,p3)+w3*m4;
    if(!pos5(den4))return false;
    R z4=c4*sq(M)*e*length25(y4)/den4;
    if(!pos5(o-c4*z4))return false;
    V extra=((t4/(M+w3))*y4+z4*p3)/w3;
    V R4=offset5(M,o,m4,f4,s4)*y4+(o-sq(M))/(m4+f4)*extra;
    p=g.dd[k]*S-g.power0[k]*X+dp3-Q*dy4-c4*R4;
    R pp=e*length25(p);
    if(!pos5(o-pp))return false;
    wr=jsqrt5(o-pp);
    // Numerator wr*X_G - S. Reference plane is the d Gaussian plane.
    image=g.image0[k]*X+g.db[k]*S+(o-g.A*Q)*dy4+g.A*dp3+(o-g.A*c4)*R4;
    return true;
}
DFRAME bool axis_contact5(const Frame5& g,int k,I radius,I f,I& slope,I& image){
    using V=Vec5<I>;
    V h,p;I w;
    if(!contact5(g,k,V(I(1.),I(0.)),V(),I(0.),sq(radius/f),h,p,w))return false;
    image=radius*h.a/w;slope=radius*p.a/w;
    return slope.valid()&&image.valid();
}
template<class R> DFRAME bool off_contact5(const Frame5& g,I sine,I cosine,int k,
                 R iF,I fmin,I alpha,const double* node,I *out){
    using V=Vec5<R>;
    R x=I(6.25)*loadI(node)*iF,y=I(6.25)*loadI(node+2)*iF;
    V X(cosine*x,cosine*y),S(I(0.),sine),h,p;R w;
    if(!contact5(g,k,X,S,x*sine,R(I(1.)),h,p,w))return false;
    R r=h.b+sine*length25(p)/(I(1.)+w);
    R q=p.b-g.dd[1]*sine+g.dd[1]*sine*length25(p)/(I(1.)+w);
    out[0]=span5(fmin*(h.a+alpha*p.a)/w);
    out[1]=span5(fmin*(r+alpha*q)/w);
    out[2]=span5(fmin*p.a/w);
    out[3]=span5(fmin*q/w);
    for(int j=0;j<4;j++)if(!out[j].valid())return false;
    return true;
}
