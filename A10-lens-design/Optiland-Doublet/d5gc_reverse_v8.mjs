/* First rows of all three sensor matrices, exact d power constraint.
   Reverse ray from the sensor first. The d power then has a scalar
   polynomial closure of degree at most five in the front thickness. */
function allMatrices(ar,g,c,t,d){
 const {r,add,sub,mul,div}=ar;
 return [0,1,2].map(j=>{
   const N=[r(1),g[0][j],r(1),g[1][j],r(1)];
   let A=r(1),B=r(0),C=r(0),D=r(1);
   for(let h=0;h<4;h++){
      const p=mul(c[h],sub(N[h+1],N[h]));
      C=sub(C,mul(A,p));D=sub(D,mul(B,p));
      let k=h===3?d:div(t[h],N[h+1]);
      A=add(A,mul(k,C));B=add(B,mul(k,D));
   }
   return [A,B,C,D];
 });
}
function firstRows(ar,src){
 const {r,mul,add,div,neg}=ar;
 const g=src.glass.map(a=>a.map(r)),z=src.z.map(r);
 const h=inverseFactory(ar).shape(z,g);
 const f=h.f,d=add(h.Zd,div(z[6],mul(f,10))),t=z.slice(3,6).map(v=>div(mul(v,10),f));
 const records=allMatrices(ar,g,h.c,t,d);
 return {g,z,f,d,h,t,records,alpha:records.map(a=>a[0]),beta:records.map(a=>a[1]),exit:neg(h.c[0])};
}
function reverseSystem(ar,glass,alpha,beta,c4,Dd,f){
 const {r,add,mul,sub,neg,div}=ar;
 const n=glass[1],m=glass[0];
 const x=n.map(a=>sub(a,1)),y=x.map((a,i)=>div(a,n[i]));
 const w=beta.map((z,i)=>add(alpha[i],mul(sub(1,m[i]),c4,z)));
 const v=w.map((a,i)=>div(a,m[i]));
 const I=[r(1),r(1),r(1)];
 const dot=(a,b)=>add(...a.map((x,i)=>mul(x,b[i])));
 const cross=(a,b)=>[0,1,2].map(i=>sub(mul(a[(i+1)%3],b[(i+2)%3]),mul(a[(i+2)%3],b[(i+1)%3])));
 const w0=w.map(a=>sub(a,1));
 const h=cross(x,y),det=dot(h,I),W=dot(h,w0);
 const n0=n[1],m0=m[1],q=sub(m0,1),k=div(q,m0),l=div(sub(n0,1),n0);
 function evaluate(T){
   const b=beta.map((z,i)=>sub(z,mul(T,v[i])));
   const Z=div(dot(h,b),det),P=div(dot(cross(y,I),b),det),Q=div(dot(cross(I,x),b),det);
   const a=b.map((z,i)=>mul(sub(1,m[i]),z)),d=dot(h,a);
   const R=dot(cross(y,a),w0),S=dot(cross(a,x),w0);
   const B=sub(mul(Z,R),mul(P,d)),L=sub(mul(P,S),mul(Q,R));
   const K=sub(mul(Z,S),mul(Q,d));
   const H=add(mul(L,sub(sub(d,R),S)),mul(B,S));
   const G=sub(mul(sub(B,L),K),mul(B,L));
   const A2=sub(d,mul(T,k,W)),C2=neg(mul(q,add(sub(W,mul(d,c4)),mul(T,k,W,c4))));
   const u=add(mul(sub(n0,1),R),mul(l,S));
   const residual=add(mul(add(A2,mul(Dd,C2)),G),mul(u,H),neg(mul(l,L,S,d)));
   // Direct quartic. No division by the intermediate ray slope or
   // by the first component of the prescribed sensor row.
   const J=sub(mul(P,sub(K,L)),div(mul(Q,L),n0));
   const Hp=add(H,mul(l,L,S));
   const D2=add(1,mul(k,T,c4));
   const quartic=sub(add(G,mul(alpha[1],H)),add(mul(C2,J),mul(D2,Hp)));
   return {T,b,Z,P,Q,a,d,R,S,B,L,K,H,G,A2,C2,u,residual,J,Hp,D2,quartic};
 }
 function geometry(T){
   const p=evaluate(T),{Z,P,Q,d,R,S,B,L,H,G}=p;
   const r0=div(R,d),s0=div(S,d),c3=div(W,d),g=div(P,r0),l0=sub(mul(g,s0),Q);
   const c2=div(s0,l0),q0=sub(mul(sub(sub(Z,g),l0),c2),r0),t=div(l0,add(1,q0));
   const image=sub(sub(Z,g),t),c1=div(q0,image);
   const curv=[c4,c3,c2,c1].map(neg),mm=[T,g,t];
   const M=allMatrices(ar,glass,curv,mm,image);
   const defocus=div(M[1][0],M[1][2]);
   const z=[...curv.slice(0,3).map(a=>div(mul(100,a),f)),...mm.map(a=>div(mul(f,a),10)),
              mul(10,f,defocus),r(.5),sub(f,100)];
   return {p,r0,s0,c3,g,l0,c2,q0,t,image,c1,curv,mm,M,z,analytic_image:div(G,H)};
 }
 function polynomial(){
   // Newton interpolation in the dimensionless thickness. Integer nodes
   // keep the interval denominator small. Ascending coefficients.
   const values=Array.from({length:6},(_,j)=>evaluate(r(j)).residual);
   let v=values,out=Array.from({length:6},()=>r(0)),basis=[r(1)];
   for(let j=0;j<6;j++){
      for(let k=0;k<basis.length;k++)out[k]=add(out[k],mul(v[0],basis[k]));
      v=v.slice(1).map((x,i)=>div(sub(x,v[i]),j+1));
      const b=Array.from({length:basis.length+1},()=>r(0));
      for(let k=0;k<basis.length;k++){
        b[k]=sub(b[k],mul(j,basis[k]));b[k+1]=add(b[k+1],basis[k]);
      }
      basis=b;
   }
   return out;
 }
 return {det,W,w,evaluate,geometry,polynomial};
}
function checkReverse(entries,bits=224){
 const op=binaryBall(bits),{r,add,mul,sub,neg,div,eq,fl,width,bound}=op;
 const insist=(v,label)=>{if(!v)throw Error(label)};
 const evalP=(a,x)=>a.reduceRight((u,v)=>add(v,mul(x,u)),r(0));
 return entries.map(src=>{
   let o=firstRows(op,src);
   insist(eq(o.records[1][2],-1),'d power');
   const Dd=o.records[1][3],a=reverseSystem(op,o.g,o.alpha,o.beta,o.exit,Dd,o.f);
   const poly=a.polynomial(),t=o.t[0];
   const back=a.geometry(t);
   insist(back.z.slice(0,7).every((x,i)=>eq(x,o.z[i])),'original input');
   insist(eq(o.d,back.analytic_image)&&eq(evalP(poly,t),0),'known root');
   const checks=[];
   for(let k of ['.45','.9','1','1.11','2','7','12']){
     let T=mul(t,r(k)),z=a.geometry(T),v=z.p,s=z.M[1];
     insist(eq(v.residual,evalP(poly,T)),'degree');
     insist(eq(z.image,z.analytic_image),'image identity');
     insist(z.M.every((q,i)=>eq(q[0],o.alpha[i])&&eq(q[1],o.beta[i])),'first rows');
     insist(eq(sub(mul(v.b[1],v.Hp),v.G),mul(add(v.d,v.u),v.J)),'determinant reduction');
     insist(eq(v.quartic,mul(add(s[2],1),v.G)),'direct quartic');
     // U1 + A2 + Dd*C2 = A2*(1+C_actual)+C2*(Dd-D_actual)
     // with A2,C2 carrying d, U1 unscaled. Dd-D_actual =
     // -beta_d*(1+C_actual)/alpha_d by det=1.
     const factor=sub(v.A2,mul(v.C2,div(o.beta[1],o.alpha[1])));
     const ref=mul(add(s[2],1),v.G,factor);
     insist(eq(ref,v.residual),'power closure');
     checks.push({k,power:-fl(s[2]),remainder:width(v.residual),score_width:Math.max(...z.z.map(width)),
         direct_quartic:true});
   }
   return {key:src.key,bits,det:fl(a.det),W:fl(a.W),checks,poly:poly.map(bound),normalized:poly.map(fl)};
 });
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const invoke=new Function(pre('d5gc_conic_v8')+pre('d5gc_reverse_v8')+';return checkReverse')();
console.log(JSON.stringify(invoke(read('runs/d5gc_v8_dual.json').inputs)));
