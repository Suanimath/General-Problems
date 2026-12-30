// Run from Optiland-Doublet. Fits refer only to previous designs and
// are independent of the official evaluator. No prediction is a score.
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
function inputs(){
  const glass=read('glass.json')
  return read('runs/d5gc_split.json').entries.map(c=>{
    let d=read('models/'+c.key+'.json');
    if(c.shape[0]!==16||c.shape[1]!==64||Math.abs((c.C+c.G)/1200-c.locked)>1e-11)throw Error('missing validation');
    return [c.key,d.ids,d.ids.map(k=>glass[k]),d.state.slice(0,16),d.slot,c.G,c.C,c.locked]
  })
}
// Exact three-line air-spaced paraxial closure in two thin lenses.
// f is the d-line effective focal length. Powers are in units 1/f,
// lengths in units f. Common image and equal field weights.
const sq=x=>x*x,S=a=>a.reduce((v,z)=>v+z,0),avg=a=>S(a)/a.length;
function material(n){
 let q=n.map(z=>(z-n[1])/(n[1]-1)),V=1/(q[0]-q[2]),P=q[0]*V;
 return {q,V,P}
}
function abc(p,q,d,l=0,r=0){
 const a=1-d*p,P=p+a*q,A=a-r*P,B=d+r*(1-d*q)+A*l,Ds=1-d*q-l*P;
 return {a,P,A,B,Ds}
}
function plane(three,f){
 let y0=6.25,t=[0,1.5,3].map(x=>Math.tan(x*Math.PI/180)*f);
 let coeff=three.map(t=>[t.A,-t.P]),lateral=three.map(t=>[t.B,t.Ds]);
 for(let j=0;j<2;j++){
   let mu=avg(lateral.map(t=>t[j]));lateral.forEach(v=>v[j]-=mu)
 }
 const moments=idx=>idx.map(([a,b])=>[a*a,a*b,b*b]);
 function Q(i){return 1e6/400*(sq(y0)/2*avg(moments(coeff).map(q=>q[i]))+avg(t.map(sq))*avg(moments(lateral).map(q=>q[i])))}
 let Q0=Q(0),Q1=Q(1),Q2=Q(2),B=-Q1/Q2;
 let z=coeff.map(([a,b])=>a+B*b),l=lateral.map(([a,b])=>a+B*b);
 return {L:B*f,axial:sq(y0)/2*avg(z.map(sq))*2500,lateral:avg(t.map(sq))*avg(l.map(sq))*2500,
   check:Q0+2*B*Q1+B*B*Q2,centroidFC:(l[0]-l[2])*t[2]*1e3};
}
function thin(g,f){
 let [u,v]=g.map(material);
 let F=u.q[0]/v.q[0],C=u.q[2]/v.q[2],k=(F-C)/(F*(1+u.q[2])-C*(1+u.q[0]));
 let A=1-k,ratio=-F/A/(A-k*u.q[0]),p=1/(1+A*ratio),q=ratio*p,d=k/p;
 let abc3=[0,1,2].map(i=>abc(p*(1+u.q[i]),q*(1+v.q[i]),d));
 let check=abc3.map(z=>z.A/z.P);
 let fc=-f*A*d*q/v.V*Math.tan(Math.PI/60)*1e3;
 let from=((abc3[0].B+A*abc3[0].Ds)-(abc3[2].B+A*abc3[2].Ds))*f*Math.tan(Math.PI/60)*1e3;
 let pc=-u.V/(v.V-u.V),qc=v.V/(v.V-u.V);
 let cot=[0,1,2].map(i=>abc(pc*(1+u.q[i]),qc*(1+v.q[i]),0));
 return {k,A,ratio,p,q,d,gap:d*f,check,fc,from,contact:{p:pc,q:qc,secondary:(v.P-u.P)/(v.V-u.V),minimum:plane(cot,f)},
     minimum:plane(abc3,f),V:[u.V,v.V],P:[u.P,v.P]};
}function thick(g,s) {
 let [c1,c2,c3,c4,t1,gap,t2,bfd,epd,f]=s;
 function one(n,c1,c2,t){
   let a=f*c1*(n-1),b=f*c2*(1-n),e=t/(n*f),p=a+b-e*a*b;
   return {p,l:e*b/p,r:e*a/p}
 }
 let comp=[0,1,2].map(i=>[one(g[0][i],c1,c2,t1),one(g[1][i],c3,c4,t2)]);
 let tri=comp.map(([a,b])=>abc(a.p,b.p,a.r+b.l+gap/f,a.l,b.r));
 let min=plane(tri,f);
 let trace=tri.map((z,i)=>{
   let [a,b]=comp[i];let D=a.r+b.l+gap/f;
   let A=z.A-bfd/f*z.P,B=z.B+bfd/f*z.Ds;
   let rel=(bfd/f+b.r)/z.a;
   let second=(D/z.a+a.l)*A;
   if(Math.abs(B-rel-second)>1e-12||Math.abs(z.A*z.Ds+z.B*z.P-1)>1e-12)throw Error('matrix');
   let path=[[1,0],[0,1]];
   for(let j=0;j<4;j++){
     let n=j%2?g[j>>1][i]:1,m=j%2?1:g[j>>1][i],K=s[j]*(m-n)*f;
     path=path.map(([h,u])=>{u-=K*h;return [h+u*s[j+4]/m/f,u]});
   }
   let err=Math.max(Math.abs(path[0][0]-A),Math.abs(path[1][0]-B),Math.abs(path[0][1]+z.P),Math.abs(path[1][1]-z.Ds));
   if(err>1e-11)throw Error('physical');
   return {p:a.p,q:b.p,l1:a.l,r1:a.r,l2:b.l,r2:b.r,D,A,B,power:z.P,A0:z.a,
    cond:rel,correction:second,error:err,BFL:f*z.A/z.P}
 })
 let fcd=j=>(trace[0][j]-trace[2][j])*f*Math.tan(Math.PI/60)*1e3;
 // Hold isolated thick-lens powers while suppressing the dispersion of their principal planes.
 let a0=comp[1][0],b0=comp[1][1],d0=gap/f+a0.r+b0.l;
 let fixed=comp.map(([a,b])=>abc(a.p,b.p,d0,a0.l,b0.r));
 return {trace,lateralFC3um:['cond','correction','B'].map(fcd),min,fixed:plane(fixed,f)}
}function rankcurve(rg,s,g){
 let [n,m]=g.map(t=>t[1]),a=thin(g,s[9]).contact;
 let X=[0,1.5,3].map(theta=>Math.tan(theta*Math.PI/180)**2),V=S(X.map(sq)),U=V-3*sq(avg(X));
 let scale=1.e6*sq(6.25)/8*U*V/(4*U+V);
 let P=a.p/n+a.q/m;
 let R=(rg[0][1]-1)*(s[0]-s[1])*s[9]/n+(rg[1][1]-1)*(s[2]-s[3])*s[9]/m;
 let Q=1200*a.minimum.axial;
 return {contact_P:P,shape_P:R,geom_P:scale*P*P,geom_R:scale*R*R,thin_C:Q,
  sum_contact:scale*P*P+Q,sum_shape:scale*R*R+Q};
}// Peeking at the two historical endpoints is permitted for the response variable
// only. All input predictors use the same independent, current reference shape.
function angle(n){
 let w=[.4861327,.5875618,.6562725].map(x=>(x-.574)/(1+2.5*(x-.574)));
 let [f,c]=[0,2].map(i=>(n[i]-n[1])/(w[i]-w[1]));
 let b=(f-c)/(w[0]-w[2]),a=f-b*(w[0]+w[1]);
 return Math.atan2(a,b);
}
function distances(g0,s0,g){
 let z=s0.slice();
 for(let i=0;i<2;i++){
   let n=g0[i][1],m=g[i][1];
   z[2*i]*=(n-1)/(m-1);z[2*i+1]*=(n-1)/(m-1);z[4+2*i]*=m/n;
 }
 const base=thick(g0,s0),x=thick(g,z),u=thin(g,s0[9]);
 function err(sheet){
   return [0,2].map(k=>{
     const [A,B]=[x.trace[k],base.trace[k]];
     return [A.A-B.A,A.B-B.B].map(v=>v*1000)
   })
 }
 let d=err();
 let size=6.25**2/2,beta=avg([0,1.5,3].map(a=>sq(s0[9]*Math.tan(a*Math.PI/180))));
 let opp=i=>sq(d[0][i])+sq(d[1][i])+sq(d[0][i]-d[1][i]);
 let theta=Math.abs(angle(g[0])-angle(g[1]));
 return {...rankcurve(g0,s0,g),buchdahl:theta,abbe:1/Math.abs(u.V[0]-u.V[1]),secondary:Math.abs(u.contact.secondary),
   relative_partial:Math.abs(u.P[1]-u.P[0]),d_planes:x.fixed.check,full_matrix:x.min.check,
   shift_to_ref:(size*opp(0)+beta*opp(1))/9,
   exact_thin_gap:Math.abs(u.gap),full_ax:x.min.axial,full_lat:x.min.lateral};
}
function ranks(x){
 let a=x.map((v,i)=>[v,i]).sort((u,v)=>u[0]-v[0]),out=[];
 for(let i=0,j;i<x.length;i=j){
    j=i+1;while(j<x.length&&a[i][0]===a[j][0])j++;
    for(let k=i;k<j;k++)out[a[k][1]]=(i+j+1)/2;
 }
 return out
}
function corr(x,y){
 let a=avg(x),b=avg(y);
 return S(x.map((u,i)=>(u-a)*(y[i]-b)))/Math.sqrt(S(x.map(u=>sq(u-a)))*S(y.map(v=>sq(v-b))))
}
function order(D,ref){
 let [,rid,rg,rs]=ref,bank={};
 for(let [key,ids,g,s,slot,G,C,Q] of D){
   if(slot!==10)throw Error('stop moved');
   let name=ids.join('|');
   if(name===rid.join('|'))continue;
   if(!bank[name])bank[name]={name,predictors:distances(rg,rs,g),scores:[]};
   let y=thick(g,s);
   bank[name].scores.push({key,G,C,Q,post:y.min.check});
 }
 let pairs=Object.values(bank);
 let all=Object.keys(pairs[0].predictors),n=pairs.length;
 let Y=pairs.map(p=>p.scores.slice().sort((a,b)=>a.Q-b.Q)[0]);
 let gt=ranks(Y.map(q=>q.Q)),gc=ranks(Y.map(q=>q.C)),bg=[];
 for(let k of all){
   const x=ranks(pairs.map(q=>q.predictors[k]));
   const top=d=>pairs.map((p,i)=>[i,x[i]]).filter(r=>r[1]<=d).map(r=>r[0]);
   let seen=top(10);
   bg.push({method:k,n,rho_score:corr(x,gt),rho_C:corr(x,gc),rho_G:corr(x,ranks(Y.map(p=>p.G))),top10_score:seen.filter(i=>gt[i]<=10).length,
      bestScore10:Math.min(...seen.map(i=>Y[i].Q)),medianC10:avg(seen.map(i=>Y[i].C).sort((a,b)=>a-b).slice(4,6)),
      nAudited:pairs.map((p,i)=>p.name.endsWith(':D-ZPK1A-25')||p.name.endsWith(':FCD505')?[p.name,x[i]]:null).filter(Boolean),
      best:top(3).map(i=>pairs[i].name)});
 }
 return {anchor:ref[0],pairs,n,postfit:corr(ranks(Y.map(q=>q.post)),gc),metrics:bg}
}// Preselection diagnostic. Whole glass pairs held out, including all
// records with either the same front or the same rear material.
// A single ridge (no hyperparameter search or pair-specific tuning).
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
function ridge(train,x,target,lambda=.05){
    const n=train.length,d=x.length;
    let y=train.map(r=>target(r));let y0=avg(y);
    let columns=x.map((t,j)=>train.map(r=>r.x[j])),mu=columns.map(avg);
    let sd=columns.map((q,j)=>Math.sqrt(avg(q.map(z=>sq(z-mu[j]))))||1);
    let a=columns.map((q,j)=>q.map(z=>(z-mu[j])/sd[j]));
    let dot=(u,v)=>avg(u.map((r,k)=>r*v[k]));
    let w=solve(a.map((u,i)=>a.map((v,j)=>dot(u,v)+(i===j?lambda:0.))),a.map(u=>dot(u,y.map(t=>t-y0))));
    return y0+S(w.map((v,j)=>v*(x[j]-mu[j])/sd[j]));
}
function regfeatures(g){
  let [u,v]=g.map(material),V=v.V-u.V;
  let p=-u.V/V,q=1-p,t=1/g[0][1],b=1/g[1][1],j=(u.P-v.P)/V;
  return [t,b,Math.log(u.V),Math.log(v.V),p,p*t,q*b,p*t+q*b,u.P-v.P,j]
}
function fitset(rows,D){
 let samples=rows.pairs.map(p=>{
    let [n,m]=p.name.split('|');
    let q=D.find(a=>a[1].join('|')===p.name);
    let y=p.scores.slice().sort((a,b)=>a.Q-b.Q)[0];
    return {n,m,p,y,x:regfeatures(q[2]),floor:p.predictors.thin_C}
 });
 for(let q of samples){
    const train=samples.filter(a=>a.n!==q.n&&a.m!==q.m);
    let G=Math.exp(ridge(train,q.x,a=>Math.log(a.y.G)));
    let C=sq(Math.max(0.,Math.sqrt(q.floor)+ridge(train,q.x,a=>Math.sqrt(a.y.C)-Math.sqrt(a.floor))));
    q.p.pred={G,C,train:train.length,total:G+C,simple:G+q.floor};
 }
 let t=samples.map(q=>q.y);let ranksQ=ranks(t.map(v=>v.Q));
 const sorted=(V,top)=>ranks(V).map((v,i)=>[v,i]).filter(([r])=>r<=top).sort((a,b)=>a[0]-b[0]).map(v=>v[1]);
 const stat=(name,field,values)=>{
    let b=field=='Q'?1200:1,V=t.map(z=>z[field]*b);
    let rho=corr(ranks(V),ranks(values)),mae=avg(V.map((v,i)=>Math.abs(v-values[i])));
    let good=sorted(values,10),h=sorted(V,10);
    return {name,field,rho,mae,recovered10:good.filter(i=>h.includes(i)).length,
       best_actual:Math.min(...good.map(i=>V[i])),
       first:good.slice(0,3).map(j=>[samples[j].p.name,ranksQ[j],values[j],V[j]])}
 };
 const sel=f=>samples.map(a=>f(a.p.pred,a.p.predictors));
 rows.leaveBothOut=[stat('contact C','C',sel((a,b)=>b.thin_C)),stat('ridge C','C',sel(a=>a.C)),
   stat('ridge G','G',sel(a=>a.G)),stat('sum','Q',sel(a=>a.total)),stat('sum no C regression','Q',sel(a=>a.simple))];
 return rows;
}
const d=inputs();
const rows=fitset(order(d.slice(1),d[0]),d);
console.log(JSON.stringify(rows))
