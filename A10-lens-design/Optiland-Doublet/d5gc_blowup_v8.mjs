/* Change the forward front element coordinates to its first curvature
   u and second radius s. Eliminate center thickness directly, without
   dividing by the near-zero determinant d of the reverse second solve. */
function blownChart(op,L,u,alpha,beta,sys,tmin,zmin,lim,mode,endpoint=false,apex=false,rim=false){
 const {r,add,sub,mul,div,neg,eq}=op;
 const [m,n]=L,nd=n[1],md=m[1],l=div(sub(md,1),md),k=div(sub(nd,1),nd);
 const x=n.map(a=>sub(a,1)),y=x.map((a,i)=>div(a,n[i])),I=[r(1),r(1),r(1)];
 const dot=(a,b)=>add(...a.map((x,i)=>mul(x,b[i])));
 const cross=(a,b)=>[0,1,2].map(i=>sub(mul(a[(i+1)%3],b[(i+2)%3]),mul(a[(i+2)%3],b[(i+1)%3])));
 const h=cross(x,y),J0=dot(h,I),D0=sys.evaluate(0).d,D=sub(sys.evaluate(1).d,D0);
 const {w}=sys;
 return (v,replay=false)=>{
    const s=mul(mode,v),F=neg(add(D0,mul(sys.W,s))),d=mul(D,s),W=neg(D);
    const b=beta.map((q,j)=>sub(mul(q,D),div(mul(F,w[j]),m[j])));
    const Z=div(dot(h,b),J0),P=div(dot(cross(y,I),b),J0),Q=div(dot(cross(I,x),b),J0);
    const inv=div(1,sub(mul(x[0],y[2]),mul(x[2],y[0])));
    const Y=w.map((a,j)=>add(mul(sub(a,1),d),mul(sub(1,m[j]),b[j])));
    const R=mul(inv,sub(mul(Y[0],y[2]),mul(Y[2],y[0])));
    const S=mul(inv,sub(mul(Y[2],x[0]),mul(Y[0],x[2])));
    const B=sub(mul(Z,R),mul(P,d)),N=sub(mul(P,S),mul(Q,R)),K=sub(mul(Z,S),mul(Q,d));
    const H=add(mul(N,sub(sub(d,R),S)),mul(B,S)),G=sub(mul(sub(B,N),K),mul(B,N));
    const Hp=add(H,mul(k,N,S)),J=sub(mul(P,sub(K,N)),div(mul(Q,N),nd));
    const D2=sub(D,mul(F,l,u)),PF=mul(sub(md,1),sub(D2,mul(d,u)));
    const U=add(d,mul(sub(nd,1),R),mul(k,S)),PR=sub(mul(d,Hp),mul(U,H));
    const quartic=sub(add(G,mul(alpha[1],D,H)),add(mul(PF,J),mul(D2,Hp)));
    const tmargin=sub(mul(s,N,N),mul(tmin,R,H)),zmargin=sub(G,mul(zmin,D,H));
    const left=add(mul(lim,d),W),right=sub(mul(lim,d),W);
    const total=sub(Z,mul(add(tmin,zmin),D)),front=sub(F,mul(D,tmin));
    if(replay){
       const T=div(F,D),g=sys.geometry(T);
       const check=(a,b,name)=>{if(!eq(a,b))throw Error('blown chart '+name)};
       check(g.curv[1],div(1,s),'radius');check(g.g,div(mul(P,s),R),'gap');
       check(g.t,div(mul(s,N,N),mul(R,H)),'t');
       check(g.image,div(G,mul(D,H)),'image');check(g.p.Z,div(Z,D),'Z');
       check(quartic,mul(G,add(1,g.M[1][2])),'power');
       for(let j of [0,1]){
          const [c1,c2]=g.curv.slice(2*j,2*j+2),m=L[j][1],th=g.mm[2*j];
          const p=mul(sub(m,1),add(sub(c1,c2),mul(div(sub(m,1),m),th,c1,c2)));
          check(j?PR:PF,j?div(mul(p,d,G),D):mul(p,d,-1),'isolated');
       }
    }
    const extra=endpoint?endpointClosure(op,{Z,P,Q,d,R,S,D,PF,D2,U,n:nd,tmin,zmin,alpha:alpha[1],total},
       replay?sys.geometry(div(F,D)):null):{};
    if(apex){
       const angle=mul(r('0.05233'),add(F,d));
       extra.chief0=add(d,angle);extra.chief1=sub(d,angle);
    }
    if(rim){
       if(mode!==1||md[0]<r('1.63')[1]||md[1]>r('1.66')[0])throw Error('meridional bound');
       const p=div(u,lim),aLo=add(r('0.05233'),mul(p,r('.818'))),aHi=add(r('0.05234'),mul(p,r('.82')));
       const B=sub(mul(D,aLo),mul(u,d)),E=sub(mul(u,add(F,d)),D);
       extra.rim0=add(B,mul(E,sub(r('.07'),mul(r('1.05'),aHi))));
       extra.rim1=add(B,mul(E,r('.053')));
       const A=add(r('0.05233'),mul(p,r('.988'))),H=add(r('0.05234'),p);
       const J=sub(mul(D,A),mul(u,d));
       extra.cone=sub(r('.25'),p);
       extra.rim2=add(J,mul(E,sub(r('.084'),mul(r('.70'),H))));
       extra.rim3=add(J,mul(E,r('.053')));
    }
    return {quartic,d,W,R,P,Q,N,S,H,G,PF,PR,tmargin,zmargin,left,right,total,front,...extra};
 };
}

