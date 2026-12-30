function nearTwin(R){
let S=R.raw,N=R.optical.map(x=>x[1]);
let data=N.map((n,i)=>{
 let [rf,ct,x]=S[i*2], [rb,g,y]=S[i*2+1];
 let a=(n-1)/rf,b=(1-n)/rb,e=ct/n,p=a+b-e*a*b,l=e*b/p,r=e*a/p;
 return {n,i,ct,g,ap:Math.max(x,y),a,b,e,p,l,r,petzval:(a+b)/n}
})
function look(j){
  let i=data[j],k=data[j+1]
  let H=1-i.p*i.l,K=1-k.p*k.r,E=i.e,F=k.e;
  let U=(i.p*i.l)**2/(i.n*E),V=(k.p*k.r)**2/(k.n*F);
  let root=(U*F-V*E)/(U*K+V*H),lo=(2/i.n-E)/H,hi=(F-2/k.n)/K;
  let d=(u)=>u*(U/(E+H*u)-V/(F-K*u))
  let w=Math.sqrt(U*E),y=Math.sqrt(V*F),peak=Math.max(lo,Math.min(hi,(w*F-y*E)/(w*K+y*H)))
  let after=[i,k].map(({p,n,l,r,ap},z)=>{
    if(z)l-=root;else r+=root;
    let e=l+r-p*l*r,ct=n*e;
    let cf=p*r/e/(n-1),cb=-p*l/e/(n-1);
    let f=c=>c*ap**2/(1+Math.sqrt(1-(c*ap)**2))
    return {ct,rf:1/cf,rb:1/cb,edge:ct+f(cb)-f(cf),margin:1-Math.max(Math.abs(cf),Math.abs(cb))*ap}
  })
  return {lens:j+1,root,H,K,centerWindow:[lo,hi],inside:lo<=root&&root<=hi,peak,interval:[Math.min(d(lo),d(hi)),d(peak)],after}
}
return {data,total:data.reduce((s,x)=>s+x.petzval,0),estimates:[0,1,3,4].map(look)}
}
function clearance(R,op){
const data=op.data;
function margin(j,u,w){
  const S=R.raw.map(y=>y.slice());
  S[2*j-1][1]+=w;
  let q=0;
  for(let k=j;k<=j+1;k++){
    let {p,n,l,r}=data[k];if(k==j){l-=w;r+=u}else{l-=u}
    let e=l+r-p*l*r,ct=n*e;
    let cf=p*r/e/(n-1),cb=-p*l/e/(n-1);
    S[2*k][1]=ct;S[2*k][0]=1/cf;S[2*k+1][0]=1/cb;q+=p*(l+r)/(e*n)-data[k].petzval
  }
  let r=k=>data[Math.floor(k/2)].ap;
  let sag=(k,a)=>a*a/(S[k][0]*(1+Math.sqrt(1-(a/S[k][0])**2)));
  let track=S.reduce((a,x)=>a+x[1],0);
  let slack=[80-track];
  for(let k=2*j-1;k<=Math.min(10,2*j+3);k++){
    let a=Math.min(r(k),r(k+1));slack.push(S[k][1]-(k%2?0:2),S[k][1]+sag(k+1,a)-sag(k,a)-(k%2?0:1))
  }
  return {S,u,w,track,q,slack,minimum:Math.min(...slack)}
}
function generate(j,w){
  let i=data[j],k=data[j+1],l=i.l-w;
  let E=l+i.r-i.p*l*i.r,F=k.e;
  let H=1-i.p*l,K=1-k.p*k.r;
  let U=(i.p*l)**2/(i.n*E),V=(k.p*k.r)**2/(k.n*F);
  let d=i.p*(l+i.r)/(i.n*E)-i.petzval;
  let A=-d*H*K-U*K-V*H,B=d*(H*F-K*E)+U*F-V*E,C=d*E*F;
  let disc=B*B-4*A*C;
  if(disc<0)return [];
  return [1,-1].map(sign=>margin(j,(-B+sign*Math.sqrt(disc))/(2*A),w)).sort((a,b)=>Math.abs(b.u)-Math.abs(a.u))
}
let out=[];
for(let j of [4]){
 let samples=[0.,.10025,.1005].flatMap(w=>generate(j,w));
 out.push({lens:j+1,samples})
}
return out;
}
// Independent physical probe. SI lengths here are millimetres, radii
// are signed. A shared sensor with fixed f/number, no colour refocus.
const sq=x=>x*x, sum=a=>a.reduce((x,y)=>x+y,0);
function system(S,optics){
  let A=1,B=0,C=0,D=1,n=1,ap;
  for(let j=0;j<12;j++){
    let m=j%2?1:optics[j>>1][1],K=(m-n)/S[j][0],t=S[j][1]/m;
    if(j===5)ap=[A,B];
    C-=K*A;D-=K*B;
    if(j!==11){A+=t*C;B+=t*D}
    n=m
  }
  return {A,B,C,D,ap};
}
function coordinates(S,optics){
  let {A,C}=system(S,optics);
  const p=S.map(z=>100/z[0]);
  return [...p,...S.slice(0,-1).map(t=>t[1]),20*(S[11][1]+A/C)]
}
function transform(x,optics,f=49.50000001,fn=4.079999999){
  const S=Array.from({length:12},(_,i)=>[x[i]!==0?100/x[i]:Infinity,i===11?0:x[12+i]]);
  let {A,C,ap}=system(S,optics);
  const k=-f*C;
  if(!(k>.1&&k<7.&&ap[0]>.08))return;
  S[11][1]=-A/C+x[23]*.05;
  for(let j=0;j<12;j++){S[j][0]*=k;S[j][1]*=k}
  return {S,f,fn,k,stop:ap[0]*f/(2*fn),ap:[ap[0],ap[1]*k]};
}
function quadrature(n,m){
  const Q=[[0,0,0],[0,-1,0],[0,1,0]];
  for(let i=0;i<n;i++){
    let x=Math.cos(Math.PI*(i+.75)/(n+.5)),dp;
    for(let j=0;j<15;j++){
      let a=1,b=x;
      for(let k=1;k<n;k++){let c=((2*k+1)*x*b-k*a)/(k+1);a=b;b=c}
      dp=n*(x*b-a)/(x*x-1);
      if(Math.abs(b/dp)<2e-16)break;
      x-=b/dp;
    }
    let r=Math.sqrt((x+1)*.5),w=1/((1-x*x)*dp*dp*m);
    for(let k=0;k<m;k++){
      let a=(k+.5)*Math.PI/m;
      Q.push([r*Math.sin(a),r*Math.cos(a),w])
    }
  }
  if(Math.abs(Q.reduce((v,t)=>v+t[2],0)-1.)>1e-12)throw Error("weight");
  return Q;
}
function physical(c,optics,quad,fields=[0,7,10,12,14],cache=null){
 if(!c)return;
 const {S,stop,ap,f}=c,cur=S.map(t=>1/t[0]),period=S.map(t=>t[1]);
 const r=new Float64Array(12),dist=[],result=[],slopes=[],cells=[],st=[];
 let g=1e5,aim=0,mm=0,k0=0;
 let da,ds,co,si,start,t;
 function trace(x,y,isAim,store){
   let u=0,v=si,w=co,n=1,dzh=0;
   for(let j=0;j<12;j++){
     const cv=cur[j],h=x*x+y*y,s=w-cv*(x*u+y*v),b=Math.sqrt(s*s-cv*cv*h);
     const L=cv*h/(s+b),dz=L*w;
     x+=L*u;y+=L*v;
     if(isAim&&j===5){da=x;ds=y;return}
     if(store){
       r[j]=Math.max(r[j],x*x+y*y);
       if(j)g=Math.min(g,period[j-1]+dz-dzh);
       dzh=dz;
     }
     let m=j%2?1:optics[j>>1][t],k=n/m;
     let p=Math.sqrt(1-k*k*(1-b*b))-k*b;
     u=u*k-p*cv*x;v=v*k-p*cv*y;w=w*k+p*(1-cv*dz);n=m;
     if(!(w>0)){da=NaN;ds=NaN;return}
     let k1=(period[j]-dz)/w;
     x+=u*k1;y+=v*k1;
   }
   if(store){slopes.push(u/w,v/w)}
   da=x;ds=y;
 }
 const samples=new Float64Array(6*quad.length);
 for(const a of fields){
   let theta=a*Math.PI/180;
   si=Math.sin(theta);co=Math.cos(theta);
   let mean=0,L=0,bound;
   for(t=0;t<3;t++){
     for(let ii=0;ii<quad.length;ii++){
       const q=quad[ii],tx=q[0]*stop,ty=q[1]*stop;
       let x=cache?cache[k0]:tx/ap[0],y=cache?cache[k0+1]:(ty-ap[1]*si/co)/ap[0];
       let err=1;
       for(let it=0;it<14;it++){
          trace(x,y,true,false);
          let fx=da-tx,fy=ds-ty;
          err=Math.max(Math.abs(fx),Math.abs(fy));
          if(err<4e-13)break;
          if(!Number.isFinite(err))return;
          let a1=da,a2=ds;
          const h=1.e-6;
          trace(x+h,y,true,false);let xx=(da-a1)/h,yx=(ds-a2)/h;
          trace(x,y+h,true,false);let xy=(da-a1)/h,yy=(ds-a2)/h;
          let det=xx*yy-xy*yx;
          x-=(yy*fx-xy*fy)/det;y-=(xx*fy-yx*fx)/det;
       }
       if(!(err<1.e-9))return;
       aim=Math.max(aim,err);
       st.push(x,y);k0+=2;
       trace(x,y,false,true);
       if(!Number.isFinite(da+ds))return;
       samples[L++]=da;samples[L++]=ds;
       mean+=ds*q[2]/3;
       if(t===1&&ii===0)bound=a?ds/(f*Math.tan(theta))-1:0;
     }
   }
   let v=0;
   for(let i=0;i<3*quad.length;i++){
      const p=1000*Math.sqrt(quad[i%quad.length][2]/3/fields.length);
      let u=p*samples[2*i],w=p*(samples[2*i+1]-mean);v+=u*u+w*w;
      result.push(u,w);
   }
   dist.push(bound);cells.push(v)
 }
 const clear=Array.from(r,s=>Math.sqrt(s)+1e-8);
 const blank=clear.map((s,i)=>Math.max(clear[i|1],clear[i&~1]));
 const slack=[];
 for(let i=0;i<12;i++){
   const u=period[i];slack.push(u-(i===11?10:i%2?0:2)-1.e-9);
   if(i<11){
      let x=Math.min(blank[i],blank[i+1]);
      const sag=c=>c*x*x/(1+Math.sqrt(1-c*c*x*x));
      slack.push(u+sag(cur[i+1])-sag(cur[i])-(i%2?0:1)-1e-9)
   }else slack.push(1);
 }
 slack.push(80-sum(period)-2e-9);
 for(let j=0;j<12;j++)slack.push(1-Math.abs(cur[j])*blank[j]);
 for(let d of dist)slack.push((.02-Math.abs(d))*f)
 if(!Number.isFinite(sum(slack)))return;
 const raw=sum(cells)
 return {cells,slack,travel:g,aim,seed:st,raw,score:raw/625,rms:Math.sqrt(raw),result,slopes,dist,clear};
}
const R={"raw":[[19.51628877805907,2.42617780796696,8.994548711163423],[52.91357796087123,2.1521974656074967,8.662885026098657],[-74.39665323112791,2.0000000010000005,8.181411721469107],[17.81344611062433,8.054062481426673,7.157505208504323],[18.243357813910933,2.169040702721944,5.853932325787462],[-83.95877089128714,0.14718030847304242,5.612508831363291],[59.515090947087685,15.701007401123292,5.636718923450869],[-11.472120119190418,0.003176693652972022,5.515451923135119],[-11.486796928429213,20.48380350084975,5.512902347435578],[-53.929082097546214,1.8968704761511117,7.820461349776397],[-13.629403044206136,2.4760947856692184,7.820461350215395],[-58.727424301041054,10.00000000099999,8.96794566764178]],"score":0.00004236011078344606,"names":["SUMITA:K-LaFK65","NSG:Pilkington-Optiwhite","SUMITA:K-LaFK65","HIKARI:E-LF6","OHARA:S-LAH79","LZOS:Bassarab"],"optical":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728873554363,1.5673200144991184,1.5633866385024209],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]]};
const list=clearance(R,nearTwin(R))[0].samples;const Slist=[R.raw,...list.map(v=>v.S)];
// Inequality-constrained linearized RMS on the full sensor bundle.
// Active rows are added using their normalized residual and checked
// for negative prices. Damping is charged on the shape coordinates.
const dot=(a,b)=>{let z=0;for(let i=0;i<a.length;i++)z+=a[i]*b[i];return z}
function chol(A){
 let n=A.length,L=A.map(y=>new Float64Array(y));
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let v=L[i][j];for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];
    if(i===j){if(!(v>0))return;L[i][j]=Math.sqrt(v)}
    else L[i][j]=v/L[j][j]
 }
 return b=>{
    let v=new Float64Array(b)
    for(let i=0;i<n;i++){let u=v[i];for(let k=0;k<i;k++)u-=L[i][k]*v[k];v[i]=u/L[i][i]}
    for(let i=n-1;i>=0;i--){let u=v[i];for(let k=i+1;k<n;k++)u-=L[k][i]*v[k];v[i]=u/L[i][i]}
    return v
 }
}
function nnls(K,b){
 const n=b.length,g=new Float64Array(n),s=new Set();
 let count=0;
 for(;count<80;count++){
    let val=-1e-11,idx=-1;
    for(let i=0;i<n;i++)if(!s.has(i)){
       let u=(b[i]+dot(K[i],g))/Math.sqrt(K[i][i]);
       if(u<val){val=u;idx=i}
    }
    if(idx<0)break;s.add(idx);
    for(let fix=0;fix<40;fix++){
      let v=Array.from(s),sol=chol(v.map(i=>v.map(j=>K[i][j])));
      if(!sol)return;
      let d=sol(v.map(i=>-b[i])),step=1,remove=-1;
      for(let j=0;j<v.length;j++)if(d[j]<=0){
         const i=v[j];let u=g[i]<=0?0:g[i]/(g[i]-d[j]);
         if(u<=step){step=u;remove=i}
      }
      for(let j=0;j<v.length;j++){let i=v[j];g[i]=Math.max(0,g[i]+step*(d[j]-g[i]))}
      if(remove===-1)break;g[remove]=0;s.delete(remove);
    }
 }
 return {g,count}
}
function jacobian(fn,x,v,s,h,central){
 let J=[],A=v.slack.map(()=>new Float64Array(s.length));
 for(let i=0;i<s.length;i++){
   let q=x.slice();q[i+1]+=h*s[i]
   let a=fn(q,v.seed);
   q[i+1]-=2*h*s[i];
   let b=central?fn(q,v.seed):v;
   if(!a||!b)return;
   let step=central?2*h:h;
   let d=new Float64Array(v.result.length)
   for(let j=0;j<d.length;j++)d[j]=(a.result[j]-b.result[j])/step;
   for(let j=0;j<A.length;j++)A[j][i]=(a.slack[j]-b.slack[j])/step;
   J.push(d);
 }
 let H=J.map(u=>J.map(t=>dot(u,t))),g=J.map(u=>-dot(u,v.result));
 return {J,H,g,A}
}
function direction(e,v,mu,lambda){
 let {H,g,A}=e;
 const solve=chol(H.map((r,i)=>r.map((v,j)=>v+(j===i?lambda:0))));
 if(!solve)return;
 const free=solve(g),W=A.map(u=>solve(u)),b=A.map((r,i)=>dot(r,free)+v.slack[i]);
 const K=A.map((r,i)=>W.map((w,j)=>dot(r,w)+(i===j?1/(mu*mu):0)));
 let p=nnls(K,b);if(!p)return;
 let y=free.slice();
 for(let i=0;i<p.g.length;i++)if(p.g[i])
    for(let j=0;j<y.length;j++)y[j]+=W[i][j]*p.g[i];
 let proj=v.raw-2*dot(g,y)+dot(y,H.map(r=>dot(r,y)));
 for(let i=0;i<A.length;i++)proj+=sq(mu*Math.min(0,v.slack[i]+dot(A[i],y)));
 return {y,proj,prices:p.g}
}
function fit(seed,optics,plan,config={}){
 let calls=0,x=seed.slice(),hist=[],v;
 const scale=Array.from({length:23},(_,i)=>i<11?1:i===22?.5:2.5)
 const merit=(val,mu)=>val.raw+mu*mu*sum(val.slack.map(x=>sq(Math.min(0,x))));
 for(let [n,m,mu,it,reg,eps,central]of plan){
    let Q=quadrature(n,m)
    const fn=(x,seed)=>{calls++;return physical(transform(x,optics),optics,Q,undefined,seed)}
    v=fn(x);if(!v)return {x,failed:true,hist,calls};
    let e,accept=0;
    for(let k=0;k<it;k++){
       e=e||jacobian(fn,x,v,scale,eps,central);
       if(!e)break;
       let d=direction(e,v,mu,reg);
       if(!d){reg*=5.;continue}
       let z=x.slice();for(let j=0;j<scale.length;j++)z[j+1]+=scale[j]*d.y[j]
       let u=fn(z),old=merit(v,mu),next=u?merit(u,mu):Infinity;
       let ratio=(old-next)/Math.max(1.e-23,old-d.proj);
       if(next<old&&ratio>.008){
          x=z;v=u;e=null;accept++;
          if((old-next)<1.e-14*Math.max(1,old))break;
       }
       if(!(ratio>.12))reg*=6;
       else if(ratio>.72)reg=Math.max(1e-11,reg*.32)
       if(reg>1e12)break;
    }
    hist.push({n,m,mu,it,accept,calls,reg,rms:v.rms,score:v.score,slack:Math.min(...v.slack),travel:v.travel,energy:merit(v,mu)})
 }
 return {x,hist,calls};
}

const plan=[[3,4,4,24,.0005,2.e-7,false],[5,6,20,15,.0001,2.e-7,false],[7,10,100,12,.00005,1.e-6,true],[8,12,8000,10,1.e-6,4.e-7,true],[10,16,1.e6,6,3.e-8,5.e-7,true]];
const rows=[0,3,4,5,6].map(id=>({id,...fit(coordinates(Slist[id],R.optical),R.optical,plan)}));

for(let u of rows){
  const {score,travel,rms,dist,slack,aim,cells}=physical(transform(u.x,R.optical),R.optical,quadrature(16,32));
  const difference=u.x.map((b,j)=>b-rows[0].x[j]);
  u.dense={score,travel,rms,dist,slack,aim,cells,parameterMax:Math.max(...difference.map(Math.abs))};
}
console.log(JSON.stringify(rows));
