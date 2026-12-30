/* Physical reverse-row power equation, after removing the known factor
   (A2d*alpha - C2d*beta) arising from the determinant identity. */
function reversePolynomial(op,sys,alpha){
 const {r,add,mul,sub,neg,div,eq,fl}=op;
 const p=sys.polynomial().map(k=>mul(k,alpha));
 const at=t=>{const z=sys.evaluate(t);return add(z.d,z.u)};
 const a=at(0),b=sub(at(1),a);
 let q=[];
 // Choose the larger endpoint for synthetic division.
 if(Math.abs(fl(a))>Math.abs(fl(b))){
   q[0]=div(p[0],a);
   for(let j=1;j<=4;j++)q[j]=div(sub(p[j],mul(b,q[j-1])),a);
   if(!eq(p[5],mul(b,q[4])))throw Error('division constant');
 }else{
   q[4]=div(p[5],b);
   for(let j=3;j>=0;j--)q[j]=div(sub(p[j+1],mul(a,q[j+1])),b);
   if(!eq(p[0],mul(a,q[0])))throw Error('division leading');
 }
 return {q,a,b};
}
function intervalsPositive(op,poly,minimum,bits,depth=80){
  const {r,add,mul,sub,neg,div,eq,fl}=op;
  function comb(n,k){
    let z=1;
    for(let i=0;i<k;i++)z=z*(n-i)/(i+1);
    return Math.round(z);
  }
  const deg=poly.length-1;
  const coefficients=poly.map((_,j)=>{
     let v=r(0);
     for(let k=deg;k>=j;k--)v=add(mul(v,minimum),mul(poly[k],comb(k,j)));
     return div(v,comb(deg,j));
  });
  const shift=(q,s)=>[q[0]<<s,q[1]<<s];
  const classify=q=>q[0]>0n?1:q[1]<0n?-1:0;
  const cells=[];let total=0;
  function visit(a,index,d){
    if(++total>20000)throw Error('root isolation budget');
    const signs=a.map(classify);
    if(signs.every(k=>k>0)||signs.every(k=>k<0))return;
    if(d>=depth){
       let unique=!signs.includes(0)&&signs.slice(1).filter((s,i)=>s!==signs[i]).length===1;
       const N=1n<<BigInt(d);
       const value=j=>{
         if(j===N)throw Error('unresolved tail');
         return add(minimum,div(r(String(j)),r(String(N-j))));
       };
       const bound=[value(index)[0],value(index+1n)[1]];
       cells.push({index:String(index),depth:d,unique,bound});
       return;
    }
    let left=[],right=[];
    for(let j=0;j<=deg;j++){
       let d=BigInt(deg-j);
       left.push(shift(a[0],d));right.push(shift(a.at(-1),d));
       a=a.slice(1).map((v,k)=>[v[0]+a[k][0],v[1]+a[k][1]]);
    }
    visit(left,2n*index,d+1);visit(right.reverse(),2n*index+1n,d+1);
  }
  visit(coefficients,0n,0);
  return {total,cells};
}
function reverseTrial(source,glass,adjust=0,cFactor=1,bits=256,depth=80,debug=true,offset=[0,0]){
 const op=binaryBall(bits),{r,eq,fl,width,bound,add,mul,sub,div}=op;
 const model=firstRows(op,source),L=glass.map(v=>v.map(r));
 const {alpha,beta}=model;
 const Dd=add(model.records[1][3],r(offset[1]));
 const db=sub(sub(1,mul(add(alpha[1],r(offset[0])),Dd)),beta[1]);
 for(let j=0;j<3;j++){
    alpha[j]=add(alpha[j],r(offset[0]));beta[j]=add(beta[j],db);
 }
 for(let j of [0,1]){
   alpha[2*j]=add(alpha[2*j],mul(r(adjust),r(source.change[j])));
   beta[2*j]=add(beta[2*j],mul(r(adjust),r(source.change[2+j])));
 }
 if(source.focusAligned){
   const dz=div(mul(r(adjust),r(source.change[4])),model.f);
   for(let j=0;j<3;j++){
     alpha[j]=add(alpha[j],mul(dz,model.records[j][2]));
     beta[j]=add(beta[j],mul(dz,model.records[j][3]));
   }
 }
 const sys=reverseSystem(op,L,alpha,beta,mul(model.exit,r(cFactor)),Dd,model.f);
 const {q,a,b}=reversePolynomial(op,sys,alpha[1]);
 const evaluate=x=>q.reduceRight((u,v)=>add(v,mul(u,x)),r(0));
 if(debug){
   for(let T of ['.25','.74','1.11','1.98','2.75','4.9']){
     let t=r(T),g=sys.geometry(t),y=evaluate(t);
     if(!eq(y,mul(add(g.M[1][2],1),g.p.G))||!eq(y,g.p.quartic))throw Error('quartic control');
   }
 }
 const proof=intervalsPositive(op,q,div(2,model.f),bits,depth),branches=[];
 for(let w of proof.cells){
   const t=w.bound,g=sys.geometry(t);
   let d=g.M[1][2];
   if(w.unique){
     if(!eq(d,-1))throw Error('d power verification');
     for(let k=0;k<3;k++){
       if(!eq(g.M[k][0],alpha[k])||!eq(g.M[k][1],beta[k]))throw Error('rows');
     }
   }
   const failures=[];
   const test=(name,l,u=0)=>{if(l[1]<r(u)[0])failures.push(name)};
   test('airgap',g.g);test('rear_center',mul(g.t,model.f),2);
   test('focus_distance',mul(g.image,model.f),60);
   test('first_tangent',g.curv[0]);
   const reverse=descriptors(glass[0]).V>descriptors(glass[1]).V;
   const sign=reverse?1:-1;
   for(let j=0;j<2;j++){
      const n=L[j][1],p=sub(n,1),c=g.curv[2*j],b=g.curv[2*j+1],t=g.mm[2*j];
      const v=mul(p,add(sub(c,b),div(mul(t,p,c,b),n)));
      test(j?'rear_sign':'front_sign',mul(j?-sign:sign,v));
   }
   let fc=sub(div(g.M[0][0],g.M[0][2]),div(g.M[2][0],g.M[2][2]));
   fc=mul(model.f,fc);
   if(fc[0]>r('.1')[1]||fc[1]<r('-.1')[0])failures.push('focus_error');
   const row={unique:w.unique,t:fl(t),width:Math.max(...g.z.map(width)),failures,
      z:g.z.map(fl),D:fl(g.M[1][3]),fc:fl(fc),image:fl(g.image)};
   if(debug)Object.assign(row,{depth:w.depth,index:w.index,bound:bound(t),input:g.z.map(bound)});
   branches.push(row);
 }
 const result={key:source.key,adjust,cFactor,offset,beta_shift:fl(db),bits,depth,leaves:proof.total,branches};
 if(debug)Object.assign(result,{raw:q.map(bound),linear_factor:[a,b].map(bound)});
 return result;
}
function inspectReverse(rows){
 return rows.flatMap(src=>[0,1].map(v=>reverseTrial(src,src.glass,v)));
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const invoke=new Function([pre('d5gc_conic_v8'),pre('d5gc_lift_v8'),pre('d5gc_reverse_v8'),pre('d5gc_quartic_v8')].join('\n')+';return inspectReverse')();
console.log(JSON.stringify(invoke(read('runs/d5gc_v8_dual.json').inputs)));
