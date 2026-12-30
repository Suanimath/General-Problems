/* Ruling out a continuous fraction of the measured sensor-row correction.
   Each Bernstein block contains (rear radius or front T, u, fraction).
   The last axis comes from exact integer Lagrange interpolation.
   A fast outward binary64 cover is kept separate from integer rechecks. */
function transformWeights(n){
 const factorial=k=>k===0?1:k*factorial(k-1);
 let p=[];
 for(let i=0;i<=n;i++){
    let poly=[1];
    for(let j=0;j<=n;j++)if(j!==i){
      let z=Array(poly.length+1).fill(0);
      for(let k=0;k<poly.length;k++){z[k]-=poly[k]*j;z[k+1]+=poly[k]*(8-j)}
      poly=z;
    }
    p.push(poly.map(a=>BigInt(a*degreeComb(n,i)*(-1)**(n-i))));
 }
 // The kth row is evaluated with denominator n!*binomial(n,k).
 return p.map((_,k)=>({w:p.map(row=>row[k]),den:BigInt(factorial(n)*degreeComb(n,k))}));
}
function tensorMatrices(src,adj,mode,range,bits=300,check=true){
 const op=binaryBall(bits),{r,add,sub,mul,div,eq}=op;
 const powers=mode?{quartic:8,d:1,W:1,R:2,P:2,Q:2,N:4,S:2,H:6,G:8,PF:1,PR:8,tmargin:8,zmargin:8,left:1,right:1,total:2,front:1}
    :{quartic:6,d:1,W:1,R:2,P:1,Q:1,N:3,S:2,H:5,G:6,PF:1,PR:7,tmargin:7,zmargin:6,left:1,right:1,total:1,front:0};
 if(src.endpoint)for(let [k,v]of Object.entries(gapDegrees(mode)))powers[k]=v[1];
 if(src.apex){powers.chief0=1;powers.chief1=1}
 if(src.rim)Object.assign(powers,{rim0:1,rim1:1,rim2:1,rim3:1,cone:0});
 if(src.partition)powers.partition=1;
 const interpolate=x=>add(r(adj[0]),mul(x,sub(r(adj[1]),r(adj[0]))));
 const create=x=>domainMatrices(op,src,src.glass,interpolate(x),[0,0],range,mode);
 const point=Array.from({length:9},(_,i)=>create(div(i,8)));
 let slopeCertificate=null;
 if(src.partition){
    if(range[0]!==0||range[1]!==1||adj[0]!==src.partition[0]||adj[1]!==src.partition[1])throw Error('partition breaks');
    const [y0,y1]=src.partition.slice(2).map(r);
    if(y0[0]<0n||y1[0]<0n||y0[1]>r(1)[1]||y1[1]>r(1)[1])throw Error('boundary');
    if(mode){
       const [l0,h0]=point[0].start.W[0],[l1,h1]=point[8].start.W[0];
       const curve=(u,v,x)=>add(u,mul(sub(v,u),x));
       const coefs=[curve(l0,h0,y0),div(add(curve(l0,h0,y1),curve(l1,h1,y0)),2),
          curve(l1,h1,y1),h0,h1];
       if(!coefs.every(x=>x[1]<0n))throw Error('uncertified D1');
       slopeCertificate=coefs.map(op.bound);
    }
 }
 const t0=point[0],out={},W=Array.from({length:9},(_,i)=>transformWeights(i));
 const x=div(3,17),extra=check?create(x):null;
 const floor=(n,d)=>n<0n?-((-n+d-1n)/d):n/d;
 function coefficient(values,row){
    let a=0n,b=0n;
    for(let i=0;i<row.w.length;i++){
       let [l,h]=values[i],v=row.w[i];a+=v*(v>=0n?l:h);b+=v*(v>=0n?h:l);
    }
    return [floor(a,row.den),-floor(-b,row.den)];
 }
 function value(p,x){
    while(p.length>1)p=p.slice(1).map((v,j)=>add(mul(sub(1,x),p[j]),mul(x,v)));
    return p[0];
 }
 let replay=0;
 for(let k in powers){
    let P=t0.start[k],shape=[P.length,P[0].length,powers[k]+1],v=[];
    for(let i=0;i<shape[0];i++)for(let j=0;j<shape[1];j++){
       const samples=point.map(q=>q.start[k][i][j]),row=W[powers[k]].map(w=>coefficient(samples,w));
       if(check){
          if(!eq(value(row,x),extra.start[k][i][j]))throw Error('tensor degree '+k);
          replay++;
       }
       v.push(...row);
    }
    out[k]={shape,v};
 }
 return {start:out,replay,mode,range,adj,reverse:t0.reverse,tmin:t0.tmin,c0:t0.c0,cspan:t0.cspan,slopeCertificate};
}
/* Used only for interval signs, never for a score or geometric design.
   Retain integer units before a BigInt -> Number conversion. The expansion
   exceeds one rounding error for all finite normals. The minimum term
   keeps the bounds outward on the subnormal lattice as well. */
function fastCoefficients(a){
 let v=new Float64Array(2*a.v.length);
 for(let i=0;i<a.v.length;i++){
   let x=Number(a.v[i][0]),y=Number(a.v[i][1]);
   if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x)>1e285||Math.abs(y)>1e285)throw Error('range');
   v[2*i]=x-Math.abs(x)*2**-50-Number.MIN_VALUE;
   v[2*i+1]=y+Math.abs(y)*2**-50+Number.MIN_VALUE;
 }
 return {v,shape:a.shape};
}
function fastSplit(a,axis){
 const shape=a.shape,n=shape[axis],stride=axis===2?2:axis===1?shape[2]*2:shape[1]*shape[2]*2;
 if(n===1)return [a,a];
 const size=a.v.length,src=a.v,left=new Float64Array(size),right=new Float64Array(size),w=new Float64Array(2*n);
 for(let j=0;j<size;j+=n*stride)for(let k=0;k<stride;k+=2){
   for(let i=0,p=j+k;i<n;i++,p+=stride){w[2*i]=src[p];w[2*i+1]=src[p+1]}
   for(let i=0;i<n;i++){
      const last=n-1-i,l=j+k+i*stride,r=j+k+last*stride;
      left[l]=w[0];left[l+1]=w[1];right[r]=w[last*2];right[r+1]=w[last*2+1];
      for(let b=0;b<last*2;b+=2){
         const x=.5*(w[b]+w[b+2]),y=.5*(w[b+1]+w[b+3]);
         w[b]=x-(Math.abs(x)*2**-50+Number.MIN_VALUE);
         w[b+1]=y+(Math.abs(y)*2**-50+Number.MIN_VALUE);
      }
   }
 }
 return [{v:left,shape},{v:right,shape}];
}
function fastSign(a){
 if(typeof a==='number')return a;
 const v=a.v;
 if(v[0]>0){for(let i=2;i<v.length;i+=2)if(!(v[i]>0))return 0;return 1}
 if(v[1]<0){for(let i=3;i<v.length;i+=2)if(!(v[i]<0))return 0;return -1}
 return 0;
}
// Tighten signs *only on the zero set of the power polynomial*. If
// q + c F has a strict Bernstein sign then q has that sign wherever F=0.
// Floating-point ratios suggest c. A separate outward test validates
// every coefficient, so no ratio calculation needs to be certified.
function powerSign(block,F){
 if(typeof block==='number'||block.v.length!==F.v.length||block.shape.some((n,i)=>n!==F.shape[i]))return 0;
 const v=block.v,w=F.v,n=v.length;
 for(let sign of [1,-1])for(let side of [1,-1]){
   let L=0,U=Infinity,valid=true;
   for(let i=0;i<n;i+=2){
      const p=sign>0?v[i]:-v[i+1],f=side>0?w[i]:-w[i+1];
      if(f>0)L=Math.max(L,-p/f);else if(f<0)U=Math.min(U,-p/f);
      else if(p<=0){valid=false;break}
      if(L>=U){valid=false;break}
   }
   if(!valid)continue;
   let t=Math.min(.5*(L+U),1.5*L+1);
   if(!Number.isFinite(t)||t<0)continue;
   for(let i=0;i<n;i+=2){
      const p=sign>0?v[i]:-v[i+1],f=side>0?w[i]:-w[i+1],x=t*f;
      if(!(p>-(x-(Math.abs(x)*2**-50+Number.MIN_VALUE)))){valid=false;break}
   }
   if(valid)return sign;
 }
 return 0;
}
// Find a scalar t with B + tE strictly negative at both gap endpoints,
// possibly combining a different t in each spatial cell. E vanishes at
// a physical solution. B and E have exactly the same tensor degree.
function excludeGapAtPower(A){
 const a=A.B0,b=A.B1,c=A.E0,d=A.E1;
 if(!a||!b||!c||!d||[a,b,c,d].some(w=>!w.v))return false;
 if([b,c,d].some(w=>w.shape.some((n,i)=>n!==a.shape[i])))throw Error('gap basis');
 const n=a.v.length;
 for(let side of [1,-1]){
    let L=0,U=Infinity,ok=true;
    for(let [q,F]of [[a.v,c.v],[b.v,d.v]]){
       for(let i=0;i<n;i+=2){
          let p=q[i+1],f=side>0?F[i+1]:-F[i];
          if(f>0)U=Math.min(U,-p/f);else if(f<0)L=Math.max(L,-p/f);
          else if(p>=0){ok=false;break}
          if(L>=U){ok=false;break}
       }
       if(!ok)break;
    }
    if(!ok)continue;
    const t=Number.isFinite(U)?.5*(L+U):Math.max(1,L*2);
    if(!Number.isFinite(t)||t<0)continue;
    for(let [q,F]of [[a.v,c.v],[b.v,d.v]]){
       for(let i=0;i<n;i+=2){
          const x=t*(side>0?F[i+1]:-F[i]);
          if(!(q[i+1]<-(x+(Math.abs(x)*2**-50+Number.MIN_VALUE)))){ok=false;break}
       }
       if(!ok)break;
    }
    if(ok)return true;
 }
 return false;
}
function bigSplit(a,axis){
 const shape=a.shape,n=shape[axis],stride=axis===2?1:axis===1?shape[2]:shape[1]*shape[2];
 if(n===1)return [a,a];
 const size=a.v.length,src=a.v,left=Array(size),right=Array(size),w=Array(n);
 for(let j=0;j<size;j+=n*stride)for(let k=0;k<stride;k++){
   for(let i=0,p=j+k;i<n;i++,p+=stride)w[i]=src[p];
   for(let i=0;i<n;i++){
      const last=n-1-i,l=j+k+i*stride,r=j+k+last*stride;
      const h=BigInt(last),scale=x=>[x[0]<<h,x[1]<<h];
      left[l]=scale(w[0]);right[r]=scale(w[last]);
      for(let b=0;b<last;b++)w[b]=[w[b][0]+w[b+1][0],w[b][1]+w[b+1][1]];
   }
 }
 return [{v:left,shape},{v:right,shape}];
}
function bigSign(a){
 if(typeof a==='number')return a;
 if(a.v.every(t=>t[0]>0n))return 1;
 if(a.v.every(t=>t[1]<0n))return -1;
 return 0;
}
function fastAxis(A,flags,depth){
 let W=[0,0,0];
 for(let k in A){
   if(flags[k])continue;
   const block=A[k],a=block.v,shape=block.shape,n=a.length;
   let u=0;
   for(let i=0;i<n;i+=2)u=Math.max(u,Math.abs(a[i]),Math.abs(a[i+1]));
   if(u===0)continue;
   for(let axis=0;axis<3;axis++){
      if(shape[axis]===1)continue;
      const stride=axis===2?2:axis===1?shape[2]*2:shape[1]*shape[2]*2,step=stride*shape[axis];
      let z=0;
      for(let i=0;i<n;i+=step)for(let j=i;j<i+step-stride;j+=2)z=Math.max(z,Math.abs(a[j+stride]-a[j]));
      W[axis]+=Math.min(2,z/u*(shape[axis]-1))*(k==='quartic'?2:1);
   }
 }
 const winner=W.indexOf(Math.max(...W));
 return W[winner]===0?depth%3:winner;
}
function runTensor(info,depth=60,budget=20000,algorithm='fast'){
 const useBig=algorithm==='integer',split=useBig?bigSplit:fastSplit,sign=useBig?bigSign:fastSign;
 const data=useBig?info.start:Object.fromEntries(Object.entries(info.start).map(([k,v])=>[k,fastCoefficients(v)]));
 const why={},example=[],f=info.reverse?-1:1;
 let cells=0,exceptions=0,admissible=0,pending=0,hitquota=0,maxDepth=0,conditional=0;
 function walk(A,box,r){
   cells++;maxDepth=Math.max(maxDepth,r);
   if(sign(A.quartic)){why.power=(why.power||0)+1;return}
   const flags={};for(let k in A)flags[k]=sign(A[k]);
   let v=domainRule(flags,f);
   if(['dual','gap','lp'].includes(algorithm)&&['exception','unknown'].includes(v)){
      for(let k of ['zmargin','G','PR','B0','B1','E0','E1','T0','T1','V0','V1']){
         if(flags[k]!==0)continue;
         const certified=powerSign(A[k],A.quartic);
         if(!certified)continue;
         conditional++;
         flags[k]=certified;v=domainRule(flags,f);
         if(!['exception','unknown'].includes(v))break;
      }
   }
   if(['gap','lp'].includes(algorithm)&&['exception','unknown'].includes(v)&&excludeGapAtPower(A))v='gap_focus';
   if(algorithm==='lp'&&['exception','unknown'].includes(v)&&strictGap(A))v='certified_gap';
   if(!['admissible','exception','unknown'].includes(v)){why[v]=1+(why[v]||0);return}
   if(cells>=budget)hitquota++;
   if(r>=depth||cells>=budget||v==='admissible'){
      if(v==='admissible')admissible++;else if(v==='exception')exceptions++;else pending++;
      if(example.length<12){
         const geometry=x=>x===1?null:info.tmin+x/(1-x);
         example.push({box,variable:box[0].map(geometry),u:box[1].map(t=>info.c0+t*info.cspan),
            scale:box[2].map(t=>info.adj[0]+t*(info.adj[1]-info.adj[0])),v,flags});
      }
      return;
   }
   const axis=['fast','dual','gap','lp'].includes(algorithm)?fastAxis(A,flags,r):r%3;
   const left={},right={};
   for(let k in A){
      const keep=['gap','lp'].includes(algorithm)&&['A0','A1','B0','B1','E0','E1'].includes(k);
      if(flags[k]&&!keep)left[k]=right[k]=flags[k];else [left[k],right[k]]=split(A[k],axis);
   }
   const a=box[axis][0],b=box[axis][1],c=.5*(a+b);
   const B=box.slice(),C=box.slice();B[axis]=[a,c];C[axis]=[c,b];
   walk(left,B,r+1);walk(right,C,r+1);
 }
 walk(data,[[0,1],[0,1],[0,1]],0);
 return {replay:info.replay,cells,why,maxDepth,admissible,exceptions,pending,hitquota,conditional,example};
}
function tensorTrial(src,adj,mode,range,bits=300,depth=60,budget=20000,algorithm='fast'){
 const start=Date.now(),info=tensorMatrices(src,adj,mode,range,bits),built=Date.now()-start;
 return {key:src.key,adj,range,mode,bits,depth,budget,algorithm,aligned:!!src.focusAligned,endpoint:!!src.endpoint,
  ...runTensor(info,depth,budget,algorithm),apex:!!src.apex,rim:!!src.rim,partition:src.partition,slopeCertificate:info.slopeCertificate,built,ms:Date.now()-start};
}
// NODE_ENTRY
import fs from 'node:fs';
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const run=new Function(['conic','reverse','lift','blowup','domain','domain3','gap','farkas'].map(k=>pre('d5gc_'+k+'_v8')).join('\n')+';return tensorTrial')();
const inputs=JSON.parse(fs.readFileSync('runs/d5gc_v8_dual.json','utf8')).inputs;
const [j,lo,hi,mode,aligned,endpoint,apex,budget,depth,loU,hiU,partial]=process.argv.slice(2).map(Number);
const partition=partial?[lo,hi,loU,hiU]:undefined;
const range=partition?[0,1]:hiU?[loU,hiU]:mode?[.00625,1]:[0,.00625];
console.log(JSON.stringify(run({...inputs[j],focusAligned:!!aligned,endpoint:!!endpoint,apex:!!apex,partition,rim:!!Number(process.argv[15])},[lo,hi],mode,range,300,depth||60,budget||20000,process.argv[14]||'fast')));

