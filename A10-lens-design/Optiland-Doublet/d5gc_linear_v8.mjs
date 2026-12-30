/* Two linear solves reconstruct an air-spaced doublet from its three
   first columns and its last curvature. All lengths normalized by f_d.
   No isolated power, Petzval, or principal-plane determinant required. */
function solveSurface(ar,glass,target,Z,c4,f){
  const {r,add,mul,sub,neg,div}=ar;
  const [F,C,df,dc]=target;
  const n=glass[0],m=glass[1],phi=[F,r(1),C],A=phi.map((p,i)=>mul(p,add(Z,[df,r(0),dc][i])));
  const w=A.map((a,i)=>sub(mul(sub(1,m[i]),c4,a),phi[i]));
  const x=n.map(k=>sub(k,1)),y=n.map((k,i)=>div(x[i],k));
  const cross=(a,b)=>[0,1,2].map(i=>sub(mul(a[(i+1)%3],b[(i+2)%3]),mul(a[(i+2)%3],b[(i+1)%3])));
  const dot=(a,b)=>add(...a.map((x,j)=>mul(x,b[j])));
  const left=cross(x,y);
  function solve(z,c){
    let det=dot(left,z);
    return [div(dot(cross(y,z),c),det),div(dot(cross(z,x),c),det),div(dot(left,c),det),det];
  }
  const s=w.map((h,i)=>div(h,m[i]));
  const [P,Q,T,det1]=solve(s,A.map(a=>sub(a,1)));
  const b=A.map((a,i)=>sub(a,mul(T,s[i])));
  const z=b.map((v,i)=>mul(v,sub(1,m[i])));
  const [R,S,c3,det2]=solve(z,w);
  const g=div(P,R),L=sub(mul(g,S),Q),c2=div(S,L),c1=sub(sub(c2,R),S),t1=div(L,c1);
  const c=[c1,c2,c3,c4];
  const cfg=[...c.slice(0,3).map(k=>div(mul(100,k),f)),
      ...[t1,g,T].map(k=>div(mul(f,k),10)),r(0),r(.5),sub(f,100)];
  return {z:cfg,c,g,L,b,w,P,Q,R,S,A,det1,det2};
}
function verifyLinear(entries,bits=224){
  const ar=binaryBall(bits),M=inverseFactory(ar),{r,eq,mul,div,fl,width,bound}=ar;
  const insist=(v,label)=>{if(!v)throw Error(label)};
  return entries.map(src=>{
    const z=src.z.map(r),g=src.glass.map(a=>a.map(r)),origin=M.shape(z,g),target=origin.target.slice(2);
    const values=[];
    for(let [e,h]of [[1,1],[.98,1],[1,1.02],[1.001,.997],[1.1,1.2]]){
      const Z=mul(origin.Zd,e),c4=mul(origin.c[3],h),d=solveSurface(ar,g,target,Z,c4,origin.f);
      if(e===1&&h===1)insist(z.slice(0,6).every((k,i)=>eq(k,d.z[i])),'origin');
      const b=M.shape(d.z,g);
      insist(b.target.slice(2).every((k,i)=>eq(k,target[i]))&&eq(b.Zd,Z)&&eq(b.c[3],c4),'three colors');
      values.push({ratio:[e,h],det1:fl(d.det1),det2:fl(d.det2),regular:[d.R,d.L,d.c[0]].map(fl),
         z:d.z.map(fl),bounds:d.z.map(bound),width:Math.max(...d.z.map(width))});
    }
    return {key:src.key,bits,values};
  });
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const apply=new Function([pre('d5gc_conic_v8'),pre('d5gc_linear_v8')].join('\n')+';return verifyLinear')();
console.log(JSON.stringify(apply(read('runs/d5gc_v8_dual.json').inputs)));
