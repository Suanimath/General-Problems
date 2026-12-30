// Short numerical check on the fixed lists from d5_newprior.mjs.
// Gauss nodes in squared radius, three colours, one shared planar sensor.
// This code tests preselection only. Use the CLI and independent pupil
// audit to judge an actual prescription.
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const catalog={...read('glass.json'),...read('runs/r2_qualify.json').frozen_n_and_k};
const anchor=read('models/d5_bestApex.json'),lists=read('runs/d5_newprior.json').tests;

function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
function triangular(A,b,trans=false){
 let d=Float64Array.from(b),n=b.length;
 if(!trans)for(let i=0;i<n;i++){
    for(let j=0;j<i;j++)d[i]-=A[i][j]*d[j];
    d[i]/=A[i][i];
 }
 else for(let i=n-1;i>=0;i--){
    for(let j=i+1;j<n;j++)d[i]-=A[j][i]*d[j];
    d[i]/=A[i][i];
 }
 return d;
}
function chol(A){
 let n=A.length;
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let z=A[i][j];
    for(let k=0;k<j;k++)z-=A[i][k]*A[j][k];
    if(i===j){if(!(z>0.))return null;A[i][j]=Math.sqrt(z)}
    else A[i][j]=z/A[j][j];
 }
 return A;
}
function dualstep(H,c,g,A,lambda=1.e-10){
 const n=c.length;
 let L=chol(H.map((v,i)=>v.map((q,j)=>q+(i===j?lambda:0))));
 if(!L)return null;
 let x=triangular(L,c),U=A.map(v=>triangular(L,v));
 let sn=U.map(u=>Math.max(1.e-11,Math.sqrt(dot(u,u))));
 let rhs=U.map((u,k)=>(-g[k]-dot(u,x))/sn[k]);
 U=U.map((u,k)=>u.map(v=>v/sn[k]));
 let active=[],mu=new Float64Array(g.length),z=x.slice(),it=0;
 for(;it<100;it++){
    let j=-1,v=1.e-11;
    for(let k=0;k<g.length;k++){
       let q=rhs[k];
       if(active.includes(k))continue;
       for(let i=0;i<n;i++)q-=U[k][i]*(z[i]-x[i]);
       if(q>v){j=k;v=q}
    }
    if(j<0)break;
    active.push(j);
    while(active.length){
      let Q=chol(active.map(k=>active.map(i=>dot(U[i],U[k])+(k===i?1.e-11:0))));
      if(!Q)return null;
      let y=triangular(Q,triangular(Q,active.map(k=>rhs[k])),true);
      let step=1.,del=-1;
      for(let k=0;k<active.length;k++)if(y[k]<0){
         let t=mu[active[k]],p=t/(t-y[k]);
         if(p<step){step=p;del=k}
      }
      for(let k=0;k<active.length;k++)mu[active[k]]=Math.max(0,mu[active[k]]*(1-step)+step*y[k]);
      if(del<0)break;
      mu[active[del]]=0;active.splice(del,1);
    }
    z=x.slice();
    for(let k of active)for(let i=0;i<n;i++)z[i]+=mu[k]*U[k][i];
 }
 const d=triangular(L,z,true);
 return {d,mu:mu.map((v,i)=>v/sn[i]),it,active};
}

function correct(fn,z,steps=45,ls=1.e-5,limit=.92){
  let count=0,failed=0;
  function run(y){count++;let r=fn(y);if(!r)failed++;return r}
  let n=z.length,r=run(z),path=[],checks=0;
  if(!r)return null;
  let best=r.slack> -1.e-6?[z,r]:null;
  const raw=r;
  for(let i=0;i<steps;i++){
     let J=[],A=r.con.map(()=>new Float64Array(n));
     for(let k=0;k<n;k++){
        let a=z.slice(),h=1.e-6;a[k]+=h;let q=run(a);
        if(!q){a[k]-=2*h;h=-h;q=run(a)}
        if(!q)return {z,r,raw,best,path,count,failed,checks};
        let u=Float64Array.from(q.r,(v,j)=>(v-r.r[j])/h);J.push(u);
        for(let j=0;j<q.con.length;j++)A[j][k]=(q.con[j]-r.con[j])/h;
     }
     checks++;
     let H=J.map(u=>J.map(v=>dot(u,v))),c=J.map(u=>-dot(u,r.r));
     let accepted=false;
     for(let k=0;k<6&&!accepted;k++){
       let ans=dualstep(H,c,r.con,A,ls);
       if(!ans){ls*=12;continue}
       let norm=Math.max(...Array.from(ans.d,Math.abs));
       if(norm>limit*1.04&&k<4){ls*=Math.max(2,Math.min(32,norm/limit));continue}
       let t=Math.min(1.,limit/norm),gain=dot(ans.d,c);
       let p=Array.from(ans.mu,u=>Math.max(.000003,1.32*u));
       const m=x=>.5*x.loss+x.con.reduce((q,v,j)=>q-p[j]*Math.min(0,v),0);
       let v=m(r);
       for(let l=0;l<6;l++){
          let a=z.map((v,j)=>v+t*ans.d[j]),q=run(a);
          if(q&&m(q)<v-1.e-10*t*Math.abs(gain)){
             path.push([q.um,q.slack,ls,t,norm,ans.active]);
             ls=Math.max(1.e-14,ls*(t>.75?.37:t<.33?2.:1.));
             z=a;r=q;accepted=true;
             if(q.slack>=-1.e-7&&(!best||q.loss<best[1].loss))best=[z,q];
             break;
          }
          t*=.5;
       }
       if(!accepted)ls*=8.;
     }
     if(!accepted)break;
  }
  return {z,r,raw,best,path,count,failed,checks};
}
function pupil(n,m){
 let pts=[[0,0,0],[0,6.25,0],[6.25,0,0],[0,-6.25,0]];
 for(let k=1;k<=n;k++){
   let t=Math.cos(Math.PI*(k-.25)/(n+.5)),d;
   for(let j=0;j<10;j++){
      let p0=1,p1=t;
      for(let a=2;a<=n;a++){
        let p=((2*a-1)*t*p1-(a-1)*p0)/a;p0=p1;p1=p;
      }
      d=n*(p0-t*p1)/(1-t*t);
      t-=p1/d;
   }
   let w=1/((1-t*t)*d*d*m),r=6.25*Math.sqrt((t+1)*.5);
   for(let j=0;j<m;j++)pts.push([Math.cos(2*Math.PI*j/m)*r,Math.sin(2*Math.PI*j/m)*r,w]);
 }
 return pts;
}
function trace(z,S,P,f=100.99999995,sphere=false,shift=null,stat=null){
 if(stat)stat.calls++;
 const c=[z[0]*.01,z[1]*.01,z[2]*.01,0.],t=[z[3]*10,z[4]*10,z[5]*10,0.];
 let bfl=[0,0,0];
 for(let w of [1,0,2]){
   let u=0,H=1,n=1;
   for(let k=0;k<4;k++){
      let m=(k&1)?1:S[k>>1][w];
      if(k==3&&w==1)c[3]=(u+1/f)/(H*(1-n));
      u-=(m-n)*c[k]*H;H+=t[k]*u/m;n=m;
   }
   bfl[w]=-H/u;
 }
 if(!(bfl[1]>20))return null;
 let arr=new Float64Array(2*P.length*9),ray=new Float64Array(arr.length);
 let idx=0,R=[0,0,0,0],chief=[],qmin=1,walk=1;
 for(let h=0;h<=2;h++){
  let a=h*Math.PI/120,L=0,M=0,j0=idx;
  for(let w=0;w<3;w++)for(let r=0;r<P.length;r++){
    let [x,y,wt]=P[r],sn=Math.sin(a),co=Math.cos(a),n=1;
    if(sphere){let b=x*x+y*y;y-=sn/co*(c[0]*b/(1+Math.sqrt(1-c[0]*c[0]*b)))}
    let i=0,j=sn,l=co,prev=0;
    if(stat)stat.started++;
    for(let k=0;k<4;k++){
      let m=(k&1)?1:S[k>>1][w],C=c[k],u=x*x+y*y;
      let b=l-C*(x*i+y*j),s=b*b-C*C*u,a=n/m,D=1-a*a*(1-s);
      if(!(b>0&&s>0&&D>0))return null;
      let ci=Math.sqrt(s),ct=Math.sqrt(D),arc=C*u/(b+ci);
      if(k>0||!sphere)walk=Math.min(walk,prev+arc);
      qmin=Math.min(qmin,ci,ct);
      let v=l*arc,p=ct-a*ci;x+=arc*i;y+=arc*j;
      R[k]=Math.max(R[k],x*x+y*y);
      i=a*i-p*C*x;j=a*j-p*C*y;l=a*l+p*(1-C*v);n=m;
      prev=((k==3?bfl[1]:t[k])-v)/l;x+=prev*i;y+=prev*j;
    }

    if(h&&w==1&&!r)chief.push([y,j/l,f*Math.tan(a)]);
    if(stat)stat.done++;
    let g=Math.sqrt(wt)/.060;
    L+=y*wt/3;M+=j/l*wt/3;
    arr[idx]=g*x;ray[idx]=g*i/l;idx++;
    arr[idx]=g*y;ray[idx]=g*j/l;idx++;
  }
  for(let j=j0;j<idx;j+=2){
    let s=Math.sqrt(P[((j-j0)/2)%P.length][2])/.060;
    arr[j+1]-=s*L;ray[j+1]-=s*M;
  }
 }
 let df=shift??(-dot(arr,ray)/dot(ray,ray));
 for(let j=0;j<idx;j++)arr[j]+=df*ray[j];
 t[3]=df+bfl[1];
 let fc=bfl[0]-bfl[2],con=[.099999-Math.abs(fc),t[3]-60.00001,t[1]-.000001,qmin-.002];
 if(!sphere)con.push(c[0]*100.);
 for(let [y,j,T]of chief)con.push(.004999999-Math.abs((y+j*df)/T-1));
 const sag=(k,h)=>c[k]*h*h/(1+Math.sqrt(1-c[k]*c[k]*h*h));
 const b=R.map((v,i)=>Math.sqrt(Math.max(v,R[i^1]))*1.001+.00001);
 for(let i=0;i<4;i++){
   if(!(Math.abs(c[i])*b[i]<1.))return null;
   if(i%2===0){
      con.push(t[i]-2.00001,t[i]+sag(i+1,b[i])-sag(i,b[i])-1.00001);
      let power=(c[i]-c[i+1]+(1-1/S[i/2][1])*t[i]*c[i]*c[i+1]);
      con.push(power*(i?1:-1));
   }
   if(i===1) {
      let h=Math.min(b[i],b[i+1]);con.push(t[i]+sag(i+1,h)-sag(i,h)-.000001);
   }
   con.push(.99999-b[i]*Math.abs(c[i]));
 }
 let loss=dot(arr,arr);
 return {r:arr,con,loss,um:Math.sqrt(loss)*20,slack:Math.min(...con),fc,df,walk,qmin,t,c,b};
}

function tryGlass(source,cat,ids,sphere=false,mode='transfer',length=[14,11,7]){
 let a=source.z.slice(0,6),ng=ids.map(k=>cat[k]);
 let g=source.ids.map(k=>cat[k]);
 if(mode=='transfer'){
    for(let k=0;k<3;k++)a[k]*=(g[k>>1][1]-1)/(ng[k>>1][1]-1);
    a[3]*=ng[0][1]/g[0][1];a[5]*=ng[1][1]/g[1][1];
 }
 let stat={calls:0,started:0,done:0,grad:0},trace0=[];
 let shape=[[3,6],[5,8],[8,12]];
 let raw=null;
 for(let i=0;i<length.length;i++){
   const P=pupil(...shape[i]),fn=z=>trace(z,ng,P,100.99999995,sphere,null,stat);
   const w=correct(fn,a,length[i],[.001,.0001,.000001][i],.65);
   if(!w)return {ids,sphere,mode,stat,rc:-1};
   stat.grad+=w.checks;
   if(i==0)raw=w.raw.loss;
   a=w.z;trace0.push([w.r.loss,w.r.slack,w.count,w.checks]);
 }
 const s=trace(a,ng,pupil(16,64),100.99999995,sphere,null,stat);
 if(!s)return {ids,sphere,mode,stat,rc:-2};
 const h=trace(a,ng,pupil(32,128),100.99999995,sphere,s.df,stat);
 return {ids,sphere,mode,stat,raw,trace0,rc:(h&&Math.min(h.slack,s.slack)>-1.e-9&&Math.min(s.walk,h.walk)>=0)?1:0,
    z:[...a,10*s.df,.5,.99999995],slack:s.slack,walk:s.walk,fc:s.fc,score:s.loss,dense:h?.loss,cos:h?.qmin};
}

function measure(source,cat,tests,k=4){
 let out={},time=Date.now();
 for(let id of ['total','shrink','totalIn','bd','thin','abbe']){
   let tick=Date.now();let rows=[];
   for(let {glasses}of tests[id].top.slice(0,k))rows.push(tryGlass(source,cat,glasses));
   out[id]={rows,ms:Date.now()-tick};
 }
 let ref=trace(source.z,source.ids.map(k=>cat[k]),pupil(16,64),source.state[9],false,source.z[6]*.1);
 return {reference:ref.loss,ms:Date.now()-time,k,out};
}

console.log(JSON.stringify(measure(anchor,catalog,lists)));
