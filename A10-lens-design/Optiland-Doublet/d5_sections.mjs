// Small exact cross-check from ABCD multiplication at rational wavelengths.
// Works as a standalone JavaScript program. No optical packages required.
function verifyRows(ncase=180){
 let counter=36180555;
 function rnd(max){counter=(Math.imul(1664525,counter)+1013904223)>>>0;return counter%max}
 function gcd(a,b){if(a<0n)a=-a;while(b){let t=a%b;a=b;b=t}return a}
 function frac(a,b=1n){a=BigInt(a);b=BigInt(b);if(!b)throw new Error('chart pole');if(b<0n){a=-a;b=-b}
  let g=gcd(a,b);return [a/g,b/g]}
 const rat=a=>Array.isArray(a)?a:frac(a)
 function add(...as){let a=0n,b=1n;for(let q of as){let [c,d]=rat(q);a=a*d+c*b;b*=d}return frac(a,b)}
 function mul(...as){let a=1n,b=1n;for(let q of as){let [c,d]=rat(q);a*=c;b*=d}return frac(a,b)}
 function div(x,y){let [a,b]=rat(x),[c,d]=rat(y);return frac(a*d,b*c)}
 const neg=x=>mul(-1,x),sub=(x,y)=>add(x,neg(y)),sq=x=>mul(x,x)
 function same(x,y){if(sub(x,y)[0]!==0n)throw Error('mismatch')}
 function weight(){return frac(10+rnd(13),9)}
 function pr(){return frac(1+rnd(22),11)}
 function sign(){return rnd(13)<6?1:-1}
 function nz(x){return rat(x)[0]!==0n}
 const p=(a,b)=>mul(sub(a,1),b)
 let count=0,stored=0,cases={plane:0,gap:0,firstPositive:0,firstNegative:0,negativeB:0,negativeA:0},trial=0
 while(count<ncase){
  trial++
  let n=weight(),m=weight(),rho=count%8?mul(sign(),pr()):frac(0),H=pr(),l=mul(sign(),pr()),W=count%7?pr():frac(0),v=pr(),C=pr()
  let M1=add(m,frac(1,57)),N1=add(n,frac(1,41)),M2=sub(m,frac(1,108)),N2=sub(n,frac(1,88))
  function prefix(N,M) {
   let x=neg(p(N,rho)),h=add(1,div(mul(x,H),N)),u=add(x,p(N,h)),B=add(h,mul(W,u)),Z=sub(u,p(M,mul(l,B)))
   return {h,u,B,Z,T:div(mul(m,Z),M)}
  }
  let pd=prefix(n,m),f=prefix(N1,M1),c=prefix(N2,M2)
  let A=add(pd.B,mul(v,pd.Z))
  if(!nz(A)||!nz(pd.B)||!nz(pd.u)||!nz(pd.h))continue
  let c4=neg(div(add(1,mul(C,pd.Z)),p(m,A)))
  function run(N,M) {
   let a=frac(1),b=frac(0),u=frac(0),z=frac(1),s=frac(0),q=frac(0),e=frac(0)
   for(let [i,j,cur,t]of [[1,N,mul(rho,C),div(H,C)],[N,1,C,div(W,C)],[1,M,mul(l,C),div(mul(m,v),C)],[M,1,c4,0]]){
    let d=mul(sub(j,i),cur),nu=sub(u,mul(d,a)),nv=sub(z,mul(d,b))
    let w=mul(a,sub(div(u,sq(i)),div(nu,sq(j)))),I=add(u,mul(i,cur,a)),J=add(z,mul(i,cur,b))
    s=add(s,mul(w,sq(I)));q=add(q,mul(w,I,J));e=add(e,mul(w,sq(J)))
    u=nu;z=nv;a=add(a,div(mul(t,u),j));b=add(b,div(mul(t,z),j));same(sub(mul(a,z),mul(b,u)),1)
   }
   return {a,b,u,z,P:neg(u),s,q,e}
  }
  let D=run(n,m),F=run(N1,M1),R=run(N2,M2)
  same(A,D.a);same(D.P,1)
  let u=mul(C,pd.u),W0=mul(u,pd.B),K=mul(pd.u,v)
  let phiR=p(m,add(mul(C,l),neg(c4),p(m,mul(v,l,c4))))
  same(phiR,div(mul(u,add(W0,A,neg(K))),mul(A,W0)))
  let heights=[],eprime=[],elast=[]
  for(let [r,B0,M]of [[F,f,M1],[R,c,M2]]){
   let a=add(B0.B,mul(v,B0.T)),P0=div(p(M,a),p(m,A)),P1=sub(mul(pd.Z,P0),B0.Z)
   same(r.a,a);same(r.P,add(P0,mul(C,P1)))
   heights.push(a);eprime.push(add(P0,mul(C,P1)));elast.push(sub(mul(div(sub(M,1),sub(m,1)),add(1,mul(pd.Z,C)),a),mul(C,B0.Z,A)))
  }
  let L=sub(mul(F.a,R.P),mul(R.a,F.P))
  for(let eps of [frac(1,1010),frac(-1,1010)]){
   let err=sub(L,mul(eps,F.P,R.P))
   same(err,add(mul(heights[0],eprime[1]),neg(mul(heights[1],eprime[0])),neg(mul(eps,eprime[0],eprime[1]))))
   same(mul(sq(A),err),add(mul(A,heights[0],elast[1]),neg(mul(A,heights[1],elast[0])),neg(mul(eps,elast[0],elast[1]))))
   stored+=2
  }
  cases.plane+=Number(!nz(rho));cases.gap+=Number(!nz(W))
  cases.firstPositive+=Number(u[0]<0n);cases.firstNegative+=Number(u[0]>0n)
  cases.negativeB+=Number(pd.B[0]<0n);cases.negativeA+=Number(A[0]<0n);count++
 }
 return {seed:36180555,trials:trial,valid:count,exactBoundaryRows:stored,cases}
}
console.log(JSON.stringify(verifyRows(640)))
