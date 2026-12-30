/* A bivariate Bernstein test for the entire front curvature and center
   thickness half-strip, with three prescribed sensor transfer rows.
   Necessary inequalities here assume a full 6.25mm front pupil.
   The exceptional sets are never rejected solely by clearing denominators. */
function degreeComb(n,k){
 if(k<0||k>n)return 0;
 let x=1;
 for(let i=1;i<=k;i++)x=x*(n-i+1)/i;
 return Math.round(x);
}
function domainMatrices(op,source,glass,adjust=1,delta=[0,0],range=[0,1],mode=0){
 const {r,add,sub,mul,neg,div,fl,eq}=op;
 const a=firstRows(op,source);
 const beta=a.beta.map((x,j)=>add(x,r(delta[1]),j===1?0:mul(r(adjust),r(source.change[2+j/2]))));
 const alpha=a.alpha.map((x,j)=>add(x,r(delta[0]),j===1?0:mul(r(adjust),r(source.change[j/2]))));
 if(source.focusAligned){
   const dz=div(mul(r(adjust),r(source.change[4])),a.f);
   for(let j=0;j<3;j++){
      alpha[j]=add(alpha[j],mul(dz,a.records[j][2]));
      beta[j]=add(beta[j],mul(dz,a.records[j][3]));
   }
 }
 const L=glass.map(g=>g.map(r)),n=L[1][1],k=div(sub(n,1),n);
 const lim=div(a.f,r('6.25')),tmin=div(2,a.f),zmin=div(60,a.f),start=mode?div(1,lim):tmin;
 const c0=mul(lim,r(range[0])),cspan=mul(lim,sub(r(range[1]),r(range[0])));
 const dd=a.records[1][3],reverse=descriptors(glass[0]).V>descriptors(glass[1]).V;
 function at(x){
   const u=add(c0,mul(cspan,x));
   const sys=reverseSystem(op,L,alpha,beta,neg(u),dd,a.f);
   if(mode)return blownChart(op,L,u,alpha,beta,sys,tmin,zmin,lim,mode,source.endpoint,source.apex,source.rim);
   return (T,replay=false)=>{
     const q=sys.evaluate(T),{d,P,Q,R,S,L:N,G,H,Hp,C2,quartic}=q;
     const W=sys.W;
     const PF=C2,PR=sub(mul(d,Hp),mul(add(d,q.u),H));
     const tmargin=sub(mul(d,N,N),mul(tmin,R,H)),zmargin=sub(G,mul(zmin,H));
     const left=add(mul(lim,d),W),right=sub(mul(lim,d),W);
     if(replay){
        const g=sys.geometry(T);
        if(!eq(quartic,mul(G,add(1,g.M[1][2]))))throw Error('power');
        if(!eq(tmargin,mul(R,H,sub(g.t,tmin))))throw Error('rear thickness');
        if(!eq(zmargin,mul(H,sub(g.image,zmin))))throw Error('image');
        for(let j of [0,1]){
          const [c1,c2]=g.curv.slice(2*j,2*j+2),m=L[j][1],th=g.mm[2*j];
          const p=mul(sub(m,1),add(sub(c1,c2),mul(div(sub(m,1),m),th,c1,c2)));
          if(!eq(j?PR:PF,mul(p,d,j?G:-1)))throw Error('isolated power');
        }
     }
     const total=sub(q.Z,add(tmin,zmin)),front=r(1);
     const extra=source.endpoint?endpointClosure(op,{Z:q.Z,P,Q,d,R,S,D:r(1),PF,D2:q.D2,U:add(d,q.u),n,
        tmin,zmin,alpha:alpha[1],total},replay?sys.geometry(T):null):{};
     if(source.apex){
       const angle=mul(r('0.05233'),sub(mul(T,W),d));
       extra.chief0=add(d,angle);extra.chief1=sub(d,angle);
     }
     return {quartic,d,W,R,P,Q,N,S,H,G,PF,PR,tmargin,zmargin,left,right,total,front,...extra};
   };
 }
 // Degrees are in T and x respectively. The leading bounds follow from
 // R,S <= (1,2); N,B,K <= (2,3); H <= (3,5); G <= (4,6).
 const deg=mode?{quartic:[4,8],d:[1,1],W:[0,1],R:[1,2],P:[1,2],Q:[1,2],N:[2,4],S:[1,2],
   H:[3,6],G:[4,8],PF:[1,2],PR:[4,8],tmargin:[5,8],zmargin:[4,8],left:[1,1],right:[1,1],total:[1,2],front:[1,1]}:
   {quartic:[4,6],d:[1,1],W:[0,1],R:[1,2],P:[1,1],Q:[1,1],N:[2,3],S:[1,2],
   H:[3,5],G:[4,6],PF:[1,2],PR:[4,7],tmargin:[5,7],zmargin:[4,6],left:[1,1],right:[1,1],total:[1,1],front:[0,0]};
 if(source.endpoint)Object.assign(deg,gapDegrees(mode));
 if(source.apex)Object.assign(deg,{chief0:[1,1],chief1:[1,1]});
 if(source.rim)Object.assign(deg,{rim0:[1,3],rim1:[1,2],rim2:[1,3],rim3:[1,2],cone:[0,1]});
 const points=Array.from({length:mode?9:8},(_,i)=>{
   const f=at(r(i));return Array.from({length:6},(_,j)=>f(add(start,j)));
 });
 if(mode&&!source.partition&&!(points[0][0].W[1]<0n&&at(1)(start).W[1]<0n))throw Error('slope not positive');
 function newton(v){
    let basis=[r(1)],p=Array.from(v,()=>r(0));
    for(let j=0;j<p.length;j++){
       for(let k=0;k<basis.length;k++)p[k]=add(p[k],mul(v[0],basis[k]));
       v=v.slice(1).map((x,i)=>div(sub(x,v[i]),j+1));
       const b=Array.from({length:basis.length+1},()=>r(0));
       for(let k=0;k<basis.length;k++){b[k]=sub(b[k],mul(basis[k],j));b[k+1]=add(b[k+1],basis[k])}
       basis=b;
    }
    return p;
 }
 function expand(name){
    const [m,n]=deg[name];
    const p=points.slice(0,n+1).map(v=>newton(v.slice(0,m+1).map(q=>q[name])));
    const a=Array.from({length:m+1},(_,i)=>newton(p.map(y=>y[i])));
    const b=a.map((row,i)=>row.map((_,j)=>{
       let v=r(0);
       for(let k=0;k<=j;k++)v=add(v,div(mul(row[k],degreeComb(j,k)),degreeComb(n,k)));
       return div(v,degreeComb(m,i));
    }));
    return {a,b};
 }
 const matrices=Object.fromEntries(Object.keys(deg).map(k=>[k,expand(k)]));
 function value(p,x){return p.reduceRight((u,v)=>add(v,mul(x,u)),r(0))}
 let replays=0;
 for(let [X,Y]of [['-.05','.7'],['2.1','-.1'],['.15','12.1'],['.93','1.27']]){
   let x=r(X),v=r(Y),q=at(x)(add(start,v),true);
   for(let k in matrices){
      if(!eq(value(matrices[k].a.map(p=>value(p,x)),v),q[k]))throw Error('degree '+k);
      replays++;
   }
 }
 const controls=Object.fromEntries(Object.entries(matrices).map(([k,w])=>[k,w.b]));
 if(source.partition){
    const [lo,hi,y0,y1]=source.partition.map(r);
    const boundary=add(y0,div(mul(sub(r(adjust),lo),sub(y1,y0)),sub(hi,lo)));
    controls.partition=[range.map(k=>mul(mode?1:-1,sub(r(k),boundary)))];
 }
 return {start:controls,tmin:fl(start),c0:fl(c0),cspan:fl(cspan),reverse,replays,mode};
}
function domainRule(s,f){
    if(s.partition<0)return 'complement';
    if(s.rim0>0&&s.rim1>0)return 'rim';
    if(s.cone>0&&s.rim2>0&&s.rim3>0)return 'rim_99';
    if('E0' in s){const v=gapVerdict(s,f);if(v)return v}
    if(s.front<0)return 'front';
    if(s.total<0)return 'total';
    if(!s.d&&!s.W)return 'exception';
    // d=0 implies W=0. If W!=0, infer the allowed sign of d
    // independently from curvature, isolated power and positive airgap.
    let d=0;
    for(let [key,t] of [['d',s.d],['left',s.left],['right',s.right],
         ['front_power',f*s.PF],['gap',s.P*s.R],['chief0',s.chief0],['chief1',s.chief1]])if(t){
       if(d&&d!==t)return key;
       d=t;
    }
    if(!s.R&&!s.P)return 'exception';
    const R=s.R||s.P*d;
    if(!s.N&&!s.S&&!s.Q)return 'exception';
    // At finite nondegenerate geometries T_rear is positive. It
    // follows that sgn(H)=sgn(G)=sgn(d*R), independent of which
    // chart is used. A stable sign can propagate past a narrow pole.
    let h=0;
    for(let [key,t] of [['rear',d*R],['H',s.H],['G',s.G],['bfd',s.zmargin],
         ['rear_power',f*s.PR*d]])if(t){
       if(h&&h!==t)return key;
       h=t;
    }
    if(s.tmargin*d<0)return 'rear';
    let rules={gap:s.P*s.d*s.R,rear:s.tmargin*R*s.H,bfd:s.zmargin*s.H,
               front_power:f*s.PF*s.d,rear_power:f*s.PR*d*s.G,
               front_left:s.left*s.d,front_right:s.right*s.d};
    for(let k in rules)if(rules[k]<0)return k;
    return Object.values(rules).every(t=>t>0)&&s.N&&s.total&&s.front?'admissible':'unknown';
}
function domainTest(info,depth=30,budget=42000){
 function half(a){
    let x=a,left=[],right=[];
    for(let k=a.length-1;k>=0;k--){
       const U=BigInt(k),scale=p=>[p[0]<<U,p[1]<<U];
       left.push(scale(x[0]));right.push(scale(x.at(-1)));
       x=x.slice(1).map((p,j)=>[p[0]+x[j][0],p[1]+x[j][1]]);
    }
    return [left,right.reverse()];
 }
 const transpose=a=>a[0].map((_,j)=>a.map(row=>row[j]));
 function split(a,axis){
    if(axis===0)a=transpose(a);
    const parts=a.map(half);
    let L=parts.map(z=>z[0]),R=parts.map(z=>z[1]);
    return axis?[L,R]:[transpose(L),transpose(R)];
 }
 function sign(a){
    if(typeof a==='number')return a;
    if(a.every(row=>row.every(q=>q[0]>0n)))return 1;
    if(a.every(row=>row.every(q=>q[1]<0n)))return -1;
    return 0;
 }
 const why={},example=[],f=info.reverse?-1:1;
 let cells=0,exceptions=0,admissible=0,pending=0,hitquota=0,maxDepth=0;
 function walk(A,x,y,m,n){
   cells++;maxDepth=Math.max(maxDepth,m+n);
   const q=sign(A.quartic);
   if(q){why.power=1+(why.power||0);return}
   const flags=Object.fromEntries(Object.keys(A).map(k=>[k,sign(A[k])]));
   const v=domainRule(flags,f);
   if(!['admissible','exception','unknown'].includes(v)){why[v]=1+(why[v]||0);return}
   if(cells>=budget)hitquota++;
   if(m+n>=depth||cells>=budget||v==='admissible'){
      if(v==='admissible')admissible++;else if(v==='exception')exceptions++;else pending++;
      if(example.length<16){
        const loc=k=>k===2**m?null:info.tmin+k/(2**m-k);
        const cur=k=>info.c0+info.cspan*k/2**n;
        example.push({x,y,m,n,v,T:[loc(x),loc(x+1)],c:[cur(y),cur(y+1)],flags});
      }
      return;
   }
   let C={},D={},axis=m>n?1:0;
   for(let k in A){
      if(flags[k])C[k]=D[k]=flags[k];else [C[k],D[k]]=split(A[k],axis);
   }
   if(axis){walk(C,x,2*y,m,n+1);walk(D,x,2*y+1,m,n+1)}
   else{walk(C,2*x,y,m+1,n);walk(D,2*x+1,y,m+1,n)}
 }
 walk(info.start,0,0,0,0);
 return {replays:info.replays,cells,why,maxDepth,admissible,exceptions,pending,hitquota,example};
}
function domainProbe(source,glass,adjust=1,delta=[0,0],range=[0,1],bits=256,depth=48,budget=42000,mode=0){
 const tick=Date.now(),op=binaryBall(bits);
 const info=domainMatrices(op,source,glass,adjust,delta,range,mode),test=domainTest(info,depth,budget);
 return {key:source.key,glass,adjust,delta,range,bits,depth,budget,mode,...test,ms:Date.now()-tick};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const make=new Function([pre('d5gc_conic_v8'),pre('d5gc_reverse_v8'),pre('d5gc_lift_v8'),pre('d5gc_blowup_v8'),pre('d5gc_domain_v8'),pre('d5gc_gap_v8')].join('\n')+';return domainProbe')();
const adjust=process.argv[2]===undefined?1:Number(process.argv[2]);
const focusAligned=!!Number(process.argv[3]),endpoint=!!Number(process.argv[4]);
const data=read('runs/d5gc_v8_dual.json').inputs.flatMap(s=>[0,1,-1].map(m=>make({...s,focusAligned,endpoint},s.glass,adjust,[0,0],m?[.00625,1]:[0,.00625],256,48,4200,m)));
console.log(JSON.stringify(data));

