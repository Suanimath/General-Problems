/* Reciprocal chart. The shape coefficients are fixed. Solve the isolated
   d powers, matching both system color powers and both back-focus offsets.
   This additional quadratic is exact before filtering or real-ray fitting. */
function powerChart(ar){
 const {r,add,mul,neg,sub,div,fl}=ar;
 const {make,shape}=inverseFactory(ar);
 function system(glass,spec){
   const [x,y,F,C,df,dc]=spec,[n,m]=glass.map(a=>a[1]);
   function line(k,phi,delta){
      const a=glass[0][k],b=glass[1][k],d=div(sub(a,n),sub(n,1)),e=div(sub(b,m),sub(m,1));
      const u=div(mul(n,add(1,d)),a),w=div(mul(m,add(1,e)),b);
      const U=add(1,mul(x,d)),W=add(1,mul(y,e));
      const L=mul(d,W),E=mul(e,U),z=neg(div(delta,e));
      const h=neg(div(1,mul(m,add(1,e)))),s=div(sub(1,div(mul(u,U),mul(phi,w))),e);
      const V0=sub(div(phi,mul(u,w)),mul(U,W));
      const V1=mul(U,sub(W,div(1,w)));
      const V2=mul(W,sub(U,div(1,u)));
      return {L,E,h,s,z,
        K:(v,a)=>add(mul(v,h),mul(a,s),z),
        R:(v,a)=>add(mul(v,V0),mul(a,V1),V2)};
   }
   const b=line(0,F,df),c=line(2,C,dc);
   const alpha=sub(b.h,c.h),beta=sub(b.s,c.s),rhs=sub(mul(y,sub(df,dc)),sub(b.z,c.z));
   const det=sub(mul(b.L,c.E),mul(c.L,b.E)),t=sub(mul(m,sub(1,y)),1);
   function at(a){
     const v=div(sub(rhs,mul(beta,a)),alpha);
     const psi=sub(mul(y,add(sub(v,a),df)),b.K(v,a)),check=sub(mul(y,add(sub(v,a),dc)),c.K(v,a));
     const rf=b.R(v,a),rc=c.R(v,a),A=sub(mul(b.L,rc),mul(c.L,rf));
     const D=add(mul(psi,add(1,t)),neg(mul(t,v,y)));
     const value=sub(mul(D,A),mul(psi,t,y,a,det));
     return {value,a,v,psi,check,D,rf,rc,A};
   }
   function geometry(a,f){
      const result=at(a),{v,D,rf,psi}=result;
      const q=div(1,v),p=div(a,v);
      const a2=div(mul(v,t,psi),D);
      const b1=div(sub(rf,mul(b.E,p,y,a2)),mul(b.L,p,x));
      return {...result,p,q,z:make(glass,p,q,x,y,b1,a2,f)};
   }
   function coeff(){
      const a=at(0).value,b=at(1).value,c=at(-1).value;
      return [a,div(sub(b,c),2),sub(div(add(b,c),2),a)];
   }
   function roots(){
      const [a,b,c]=coeff().map(fl),D=b*b-4*a*c;
      if(!(D>=0))return [];
      if(!c)return b?[-a/b]:[];
      const t=-.5*(b+(b<0?-1:1)*Math.sqrt(D));
      return !D?[-b/(2*c)]:[t/c,a/t];
   }
   return {alpha,beta,rhs,det,at,geometry,coeff,roots};
 }
 const goal=(z,L)=>{let t=shape(z,L);return [...t.xy,...t.target.slice(2)]};
 return {system,goal};
}
function powerBounds(entries,bits=224){
 const ops=binaryBall(bits),{r,eq,fl,neg,sub,mul,div,add,bound,width}=ops;
 const {shape}=inverseFactory(ops),{system,goal}=powerChart(ops);
 const insist=(ok,label)=>{if(!ok)throw Error(label)};
 const rows=entries.map(origin=>{
   const L=origin.glass.map(x=>x.map(r)),z=origin.z.map(r);
   const state=shape(z,L),g=goal(z,L),sys=system(L,g);
   let [c,b,a]=sys.coeff(),u=div(state.target[0],state.target[1]);
   let second=sub(neg(div(b,a)),u);
   insist(!eq(u,second)&&!eq(a,0)&&!eq(sys.alpha,0),'regular');
   const branches=[u,second].map((w,j)=>{
     const rec=sys.geometry(w,state.f);
     insist(eq(rec.psi,rec.check)&&eq(rec.value,0),'back focus');
     const test=goal(rec.z,L);
     insist(test.every((s,i)=>eq(s,g[i])),'observable closure');
     if(!j)insist(rec.z.slice(0,6).every((t,i)=>eq(t,z[i])),'original geometry');
     return {power:[fl(rec.p),fl(rec.q)],ratio:fl(w),z:rec.z.map(fl),minThickness:[3,5].map(k=>rec.z[k][1]<r('1/5')[0]?'fails':rec.z[k][0]>r('1/5')[1]?'passes':'check'),
       positive_gap:rec.z[4][0]>=0n,tangent:rec.z[0][0]>=0n,sign_order:rec.p[1]<0n&&rec.q[0]>0n,
       width:Math.max(...rec.z.map(width)),interval:rec.z.map(bound),ratio_interval:bound(w)};
   });
   return {key:origin.key,leading:bound(a),quadratic:true,branches};
 });
 return {bits,denominator:String(1n<<BigInt(bits)),rows};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const combine=names=>new Function(names.map(k=>fs.readFileSync(k+'.mjs','utf8').split('// NODE_ENTRY')[0]).join('\n')+';return {powerBounds}')();
const examples=['r3fit90172','r3fit90103','d5_bestApex'].map(key=>{
 const g=read('models/'+key+'.report.json').geometry.elements;
 return {key,z:read('models/'+key+'.json').z,glass:g.map(a=>a.refractive_indices_FdC)};
});
console.log(JSON.stringify(combine(['d5gc_conic_v8','d5gc_dual_v8']).powerBounds(examples)));
