/* Gap lifting closes the R=P=0 exceptional set using the d-line power
   equation *before* eliminating the gap. P=gR makes the image numerator
   linear, reducing the feasibility checks to two gap endpoints. */
function endpointClosure(op,v,geometry=null){
 const {r,add,mul,sub,div,eq}=op;
 const {Z,P,Q,d,R,S,D,PF,D2,U,n,tmin,zmin,alpha,total}=v;
 const k=div(sub(n,1),n),K=sub(mul(Z,S),mul(Q,d));
 function evaluate(gD){
   const N=sub(mul(gD,S),mul(Q,d));
   const H=sub(mul(d,K),mul(N,add(R,S)));
   const G=sub(mul(d,sub(Z,gD),K),mul(N,add(mul(Z,R),K,mul(-1,P,d))));
   const J=sub(mul(gD,K),mul(N,add(P,div(Q,n))));
   const Hp=add(H,mul(k,N,S));
   const E=sub(add(G,mul(alpha,D,H)),add(mul(PF,J),mul(D2,Hp)));
   const T=sub(mul(N,N),mul(D,tmin,H)),B=sub(G,mul(D,zmin,H));
   const V=sub(mul(d,Hp),mul(U,H));
   const A=sub(mul(P,d),mul(gD,R));
   return {N,H,G,J,E,T,B,V,A};
 }
 if(geometry){
    const a=geometry,b=evaluate(mul(D,a.g));
    const check=(x,y,k)=>{if(!eq(x,y))throw Error('gap identity '+k)};
    check(b.N,mul(D,d,a.l0),'L');
    check(b.G,mul(b.H,D,a.image),'Z');
    check(mul(b.H,D,a.t),mul(b.N,b.N),'t');
    check(b.E,mul(b.G,add(1,a.M[1][2])),'power');
    const [c1,c2]=a.curv.slice(2),p=mul(sub(n,1),add(sub(c1,c2),mul(k,c1,c2,a.t)));
    check(mul(D,b.V),mul(p,b.G,d),'rear');
 }
 const out={};
 for(let [i,x]of [r(0),total].entries()){
   const q=evaluate(x);
   for(let k of ['E','H','T','B','V','A'])out[k+i]=q[k];
 }
 return out;
}
function gapDegrees(mode){
 let degrees={};
 for(let i of [0,1])for(let k of ['E','H','T','B','V','A']){
    degrees[k+i]=k==='H'?[3,mode?6:5]:[4,mode?8:k==='V'?7:6];
 }
 return degrees;
}
function gapVerdict(s,sign){
 if(s.A0&&s.A0===s.A1)return 'gap_range';
 if(s.E0&&s.E0===s.E1)return 'gap_power';
 if(s.H0<0&&s.H1<0)return 'gap_H';
 if(s.T0<0&&s.T1<0)return 'gap_T';
 if(s.B0<0&&s.B1<0)return 'gap_B';
 if(sign*s.d*s.V0<0&&sign*s.d*s.V1<0)return 'gap_V';
 return null;
}

