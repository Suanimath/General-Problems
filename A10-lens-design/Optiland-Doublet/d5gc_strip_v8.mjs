/* Prescribed three paraxial first columns, variable rear thickness.
   Interval Bernstein sign checks on T in [2/f,infinity). The survivors
   have only passed necessary geometry tests for a tangent front stop. */
function stripData(op,L,goals,Z,f,reverse=false){
 const {r,add,mul,sub,neg,div}=op;
 const plus=(a,b)=>Array.from({length:Math.max(a.length,b.length)},(_,i)=>add(a[i]??r(0),b[i]??r(0)));
 const minus=(a,b)=>plus(a,b.map(neg)),scale=(a,s)=>a.map(x=>mul(x,s));
 function prod(a,b){
    const out=Array.from({length:a.length+b.length-1},()=>r(0));
    for(let j=0;j<a.length;j++)for(let k=0;k<b.length;k++)out[j+k]=add(out[j+k],mul(a[j],b[k]));
    return out;
 }
 const dotP=(a,b)=>a.map((x,i)=>prod(x,b[i])).reduce(plus);
 const dot=(a,b)=>add(...a.map((v,i)=>mul(v,b[i])));
 const cross=(a,b)=>[0,1,2].map(i=>sub(mul(a[(i+1)%3],b[(i+2)%3]),mul(a[(i+2)%3],b[(i+1)%3])));
 const [F,C,df,dc]=goals,[n,m]=L,phi=[F,r(1),C],A=phi.map((a,i)=>mul(a,add(Z,[df,r(0),dc][i])));
 const x=n.map(v=>sub(v,1)),y=n.map((v,i)=>div(x[i],v)),h=cross(x,y);
 const G=A.map((a,i)=>mul(a,sub(1,m[i]))),U=G.map((g,i)=>div(g,m[i])),V=phi.map((p,i)=>div(p,m[i]));
 const slope=dot(h,U),u=div(dot(h,A.map(a=>sub(a,1))),slope),v=div(dot(h,V),slope);
 const c4=[u,v],T=[r(0),r(1)];
 const B=A.map((a,i)=>[sub(a,mul(u,U[i])),sub(V[i],mul(v,U[i]))]);
 const N=G.map((g,i)=>[mul(u,g),sub(mul(v,g),phi[i])]);
 const D2=B.map((b,i)=>scale(b,sub(1,m[i]))),H=h.map(v=>[v]);
 const D=dotP(D2,H),W=dotP(N,H);
 const J=N.map((j,i)=>minus(prod(j,D),prod(D2[i],W)));
 const B0=B.map(b=>minus(b,[r(1)]));
 // The first and third rows are distinct by normal dispersion.
 const inv=div(1,sub(mul(x[0],y[2]),mul(x[2],y[0])));
 function coordinates(z){
   const a=scale(minus(scale(z[0],y[2]),scale(z[2],y[0])),inv);
   const b=scale(minus(scale(z[2],x[0]),scale(z[0],x[2])),inv);
   return [a,b];
 }
 const [P,Q]=coordinates(B0),[R,S]=coordinates(J);
 const Ln=minus(prod(P,S),prod(Q,R)),N2=prod(R,S);
 const Hn=minus(N2,prod(plus(R,S),Ln)),CL=prod(T,prod(D,Ln));
 const t1n=prod(T,prod(D,prod(Ln,Ln))),t1d=prod(R,Hn);
 const tmin=div(2,f),limit=div(f,r('6.25')),K=scale(CL,limit);
 const BFD=mul(Z,f);
 const PF=plus(scale(R,x[1]),scale(S,y[1]));
 const PR=plus(minus(W,prod(c4,D)),scale(prod(W,c4),div(sub(m[1],1),m[1])));
 const polys={D,W,P,R,S,L:Ln,H:Hn,margin:minus(t1n,scale(t1d,tmin)),front:minus(K,Hn),
    pos:minus(K,N2),neg:plus(K,N2),pf:PF,pr:PR};
 function evalP(a,t){let h=r(0);for(let i=a.length-1;i>=0;i--)h=add(mul(h,t),a[i]);return h}
 function geometry(t){
    const gd=div(mul(t,evalP(P,t),evalP(D,t)),evalP(R,t));
    const td=div(evalP(t1n,t),evalP(t1d,t));
    const c1=div(evalP(Hn,t),evalP(CL,t)),c2=div(evalP(N2,t),evalP(CL,t));
    const c3=div(evalP(W,t),mul(t,evalP(D,t))),c4d=div(evalP(c4,t),t);
    const z=[...[c1,c2,c3].map(x=>div(mul(100,x),f)),...[td,gd,t].map(x=>div(mul(x,f),10)),r(0),r(.5),sub(f,100)];
    return {z,c:[c1,c2,c3,c4d]};
 }
 function verdict(sign){
    const s=sign,unresolved=(s.D===0&&s.W===0)||(s.R===0&&s.P===0)||(s.L===0&&s.S===0);
    if(unresolved)return {flag:0,exception:true};
    const direction=reverse?-1:1;
    const q=[s.L*s.R,s.H*s.D*s.L,s.P*s.D*s.R,s.margin*s.R*s.H,s.front*s.D*s.L,
       s.pos*s.D*s.L,s.neg*s.D*s.L,direction*s.pf*s.D,direction*s.pr*s.D];
    const ix=q.findIndex(v=>v<0);
    return {flag:ix<0?(q.every(x=>x>0)?1:0):-1,ix,exception:false};
 }
 return {tmin,polys,verdict,geometry,slope,BFD,c4,evalP};
}
function binomial(n,k){
 if(k>n||k<0)return 0;
 let u=1;for(let j=0;j<k;j++)u=u*(n-j)/(1+j);
 return Math.round(u);
}
function stripProof(op,data,depth=39,quota=18000){
 const {r,add,mul,div,fl}=op;
 function shift(a){
    const n=a.length-1,b=[];
    for(let j=0;j<=n;j++){
       let v=r(0);
       for(let k=n;k>=j;k--)v=add(mul(v,data.tmin),mul(a[k],binomial(k,j)));
       b.push(div(v,binomial(n,j)));
    }
    return b;
 }
 function half(A){
    let u=A.slice(),left=[],right=[],n=A.length-1;
    for(let j=0;j<=n;j++){
       // Exact de Casteljau at 1/2. Store a common scale factor per
       // polynomial, as only the signs of the bounds are used.
       const s=BigInt(n-j),twice=x=>[x[0]<<s,x[1]<<s];
       left.push(twice(u[0]));right.push(twice(u[u.length-1]));
       const v=[];for(let i=0;i<u.length-1;i++)v.push([u[i][0]+u[i+1][0],u[i][1]+u[i+1][1]]);
       u=v;
    }
    return [left,right.reverse()];
 }
 function sign(a){
    if(typeof a==='number')return a;
    if(a.every(t=>t[0]>0n))return 1;
    if(a.every(t=>t[1]<0n))return -1;
    return 0;
 }
 let total=0,count=0,uncertain=0,exceptions=0,pending=0,groups=[],why=Array(9).fill(0);
 const start=Object.fromEntries(Object.entries(data.polys).map(([k,x])=>[k,shift(x)]));
 function visit(table,i,d){
    total++;
    const u={},flags={};
    for(let k in table)flags[k]=sign(table[k]);
    const e=data.verdict(flags),l=i/2**d,h=(1+i)/2**d;
    if(e.flag<0){why[e.ix]++;return}
    if(e.flag>0||d===depth||total>=quota){
       if(total>=quota)pending++;
       count+=e.flag>0?1:0;uncertain+=e.flag===0?1:0;exceptions+=e.exception?1:0;
       let last=groups.at(-1);
       if(!last||last.right!==l){last={left:l,right:h,proven:0,uncertain:0,exception:0,core:null};groups.push(last)}
       last.right=h;last.uncertain+=e.flag===0?1:0;last.proven+=e.flag>0?1:0;last.exception+=e.exception?1:0;
       if(e.flag>0){if(!last.core)last.core=[l,h];else last.core[1]=h}
       return;
    }
    const left={},right={};
    for(let k in table){
       if(flags[k])left[k]=right[k]=flags[k];
       else [left[k],right[k]]=half(table[k]);
    }
    visit(left,2*i,d+1);visit(right,2*i+1,d+1);
 }
 visit(start,0,0);
 const location=s=>s===1?null:fl(data.tmin)+s/(1-s);
 for(let a of groups){a.T=[location(a.left),location(a.right)];a.enclosed_edges=a.core?.map(location)??null}
 return {total,count,uncertain,exceptions,pending,groups,why,depth};
}
function proveStrips(entries,bits=224,depth=39){
 const tick=Date.now(),op=binaryBall(bits),M=inverseFactory(op),{r,eq,div,mul,fl,width,bound}=op;
 const insist=(good,label)=>{if(!good)throw Error(label)};
 return entries.map(src=>{
    let z=src.z.map(r),L=src.glass.map(g=>g.map(r)),h=M.shape(z,L),f=h.f;
    let data=stripData(op,L,h.target.slice(2),h.Zd,f);
    const t=div(mul(10,z[5]),f),current=data.geometry(t);
    insist(z.slice(0,6).every((k,i)=>eq(k,current.z[i])),'known strip');
    insist(h.c.every((k,i)=>eq(k,current.c[i])),'curvatures');
    const checks=[];
    for(let off of ['.4','.76','1','1.18','2','10']){
       const a=data.geometry(mul(t,r(off))),G=M.shape(a.z,L);
       insist(G.target.slice(2).every((v,i)=>eq(v,h.target[i+2]))&&eq(h.Zd,G.Zd),'paraxial replay');
       checks.push({factor:off,width:Math.max(...a.z.map(width)),geom:a.z.map(fl)});
    }
    let proof=stripProof(op,data,depth);
    if(!proof.groups.some(q=>fl(t)>=q.T[0]&&(q.T[1]===null||fl(t)<=q.T[1])))throw Error('excluded witness');
    let intervals=Object.fromEntries(Object.entries(data.polys).map(([k,v])=>[k,v.map(bound)]));
    return {key:src.key,f:fl(f),bits,checks,t:fl(t),slope:bound(data.slope),proof,intervals,ms:Date.now()-tick};
 });
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const apply=new Function([pre('d5gc_conic_v8'),pre('d5gc_strip_v8')].join('\n')+';return proveStrips')();
console.log(JSON.stringify(apply(read('runs/d5gc_v8_dual.json').inputs)));
