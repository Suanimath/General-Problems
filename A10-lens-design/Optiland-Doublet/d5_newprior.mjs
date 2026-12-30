// Preselect real glasses on the 89 historical pairs. All ablations share a
// family and exclusion rule. No labels from the forward cohort enter ranking.
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
function input(){
  const c=read('glass.json'),e=read('excluded.json'),q=read('runs/d5_pairprior.json');
  const cat=Object.fromEntries(Object.entries(c).filter(([k])=>!(k in e)));
  Object.assign(cat,read('runs/r2_qualify.json').frozen_n_and_k);
  const train=q.pairs.map(p=>{
    const s=p.scores.slice().sort((a,b)=>(a.C+a.G)-(b.C+b.G))[0];
    return [p.name,p.predictors.thin_C,s.G,s.C];
  });
  return {cat,train,best:read('models/d5_bestApex.json').ids};
}
const sq=x=>x*x,S=a=>a.reduce((v,z)=>v+z,0),avg=a=>S(a)/a.length;
function material(n){
 let q=n.map(z=>(z-n[1])/(n[1]-1)),V=1/(q[0]-q[2]),P=q[0]*V;
 return {q,V,P}
}
function angle(n){
 let w=[.4861327,.5875618,.6562725].map(x=>(x-.574)/(1+2.5*(x-.574)));
 let [f,c]=[0,2].map(i=>(n[i]-n[1])/(w[i]-w[1]));
 let b=(f-c)/(w[0]-w[2]),a=f-b*(w[0]+w[1]);
 return Math.atan2(a,b);
}
function solve(A,y){
  let n=y.length;
  for(let j=0;j<n;j++) {
    let pivot=A[j][j];
    if(!(pivot>1e-10))throw Error('rank');
    for(let i=j+1;i<n;i++){
      let b=A[i][j]/pivot;
      for(let k=j+1;k<n;k++)A[i][k]-=b*A[j][k];
      y[i]-=b*y[j];
    }
  }
  for(let j=n-1;j>=0;j--){
    for(let k=j+1;k<n;k++)y[j]-=A[j][k]*y[k];
    y[j]/=A[j][j];
  }
  return y
}
function regfeatures(g){
  let [u,v]=g.map(material),V=v.V-u.V;
  let p=-u.V/V,q=1-p,t=1/g[0][1],b=1/g[1][1],j=(u.P-v.P)/V;
  return [t,b,Math.log(u.V),Math.log(v.V),p,p*t,q*b,p*t+q*b,u.P-v.P,j]
}

function diag({cat,train,best},lambda=.05,limit=18){
 const start=Date.now();
 const distance=x=>2.e6*sq(6.25)/2*sq(x[9])/(1+2*sq(1-x[9]));
 const dot=(a,b)=>S(a.map((v,j)=>v*b[j]));
 const pack=names=>names.map(n=>cat[n]);
 const key=names=>pack(names).flat().map(x=>x.toPrecision(17)).join();
 const seen=new Set(train.map(q=>key(q[0].split('|'))));seen.add(key(best));
 let X=train.map(q=>regfeatures(pack(q[0].split('|'))));
 let prior=avg(X.map((x,i)=>train[i][2]/sq(x[7])));
 let err=Math.max(...train.map((q,i)=>Math.abs(q[1]-distance(X[i]))));
 if(err>1e-8)throw Error('thin contact '+err);
 const mu=X[0].map((_,i)=>avg(X.map(a=>a[i])));
 const scale=mu.map((v,i)=>Math.sqrt(avg(X.map(a=>sq(a[i]-v)))));
 const vec=x=>x.map((v,i)=>(v-mu[i])/scale[i]);
 let Z=X.map(vec);
 const V=mu.map((v,i)=>mu.map((w,j)=>avg(Z.map(z=>z[i]*z[j]))+(i===j?lambda:0)));
 const inv=mu.map((_,i)=>solve(V.map(r=>r.slice()),mu.map((_,j)=>+(i===j))));
 const gv=z=>inv.map(a=>dot(a,z));
 const mahal=z=>Math.sqrt(dot(z,gv(z)));
 const reg=y=>{
   let m=avg(y),w=gv(mu.map((_,k)=>avg(Z.map((z,i)=>z[k]*(y[i]-m)))));
   return z=>m+dot(w,z);
 };
 let f=reg(train.map(q=>Math.log(q[2]))),h=reg(train.map(q=>Math.sqrt(q[3])-Math.sqrt(q[1])));
 const trainDistances=Z.map(mahal).sort((a,b)=>a-b);
 const used=new Set(),glasses=[];
 for(let [k,n]of Object.entries(cat)){
    let i=n.join();
    if(used.has(i))continue;
    used.add(i);glasses.push({k,n,a:angle(n),...material(n)});
 }
 let pool=[],fresh=0,outer=0,nModel=0;
 for (let u of glasses)for (let v of glasses){
    if(!(v.V>u.V))continue;
    ++outer;
    if (u.V<26||u.V>51||v.V<44||v.V>86||v.V-u.V<13)continue;
    let p=-u.V/(v.V-u.V);
    if(p< -2.15||p> -1.06)continue;
    let x=regfeatures([u.n,v.n]),z=vec(x);
    if(Math.max(...z.map(Math.abs))>12.)continue;
    let d=mahal(z);if(d>11)continue;++nModel;
    let ins=[u.k,v.k];if(seen.has(key(ins)))continue;++fresh;
    let thin=distance(x),G=Math.exp(f(z)),C=sq(Math.max(0.,Math.sqrt(thin)+h(z))),sigma=.04254*Math.sqrt(1.+sq(d)/train.length);
    const w=sq(d/4)/(1+sq(d/4));
    pool.push({glasses:ins,d,G,C,thin,total:G+C,shrink:(1-w)*G+w*prior*sq(x[7])+C,abbe:1/(v.V-u.V),bd:Math.abs(u.a-v.a),partial:Math.abs(x[9]),
       conservative:G+C+2*sigma,explore:G+C-2*sigma,Petzval:x[7]});
 }
 let tests={}; const dt=Date.now()-start;let scanned=0;
 for(let method of ['abbe','bd','thin','total','conservative','explore','Petzval','shrink']){
    let tick=Date.now();let rank=pool.slice().sort((a,b)=>a[method]-b[method]||a.glasses.join('|').localeCompare(b.glasses.join('|')));
    tests[method]={ms:Date.now()-tick,top:rank.slice(0,limit)};
    if(['total','thin','bd'].includes(method))tests[method+'In']={top:rank.filter(o=>o.d<=trainDistances.at(-1)).slice(0,limit)};
    scanned++;
 }
 return {common_ms:dt,wall_ms:Date.now()-start,scanned,prior,lambda,err,unique:glasses.length,outer,fresh,nModel,train:[trainDistances[0],trainDistances[44],trainDistances[88]],tests};
}
console.log(JSON.stringify(diag(input())));
