// First-order structural candidates. Run with node w5_turn.mjs.
// These values do not use the competition MTF and are never eligible scores.
import fs from 'node:fs';
function inputs(){
 const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
 const glass=read("glass.json"),excluded=read('excluded.json');
 const ab=read("runs/bulk_power.json").known,anchor=read("models/s4ash.json"),ids=anchor.ids;
 const wg=Object.fromEntries(Object.entries(glass).filter(([k])=>!(k in excluded)&&ab[k]));
 let N=ids.slice(4,7).map(k=>wg[k][1]);
 return {wg,ab,ids,N,fix:anchor.physical,grey:wg[ids[2]][1],select:Object.values(wg).map(g=>g[1])};
}
// First-order inverse on E5--E7. Units mm and 1/mm.
// L=(y,n*theta) and M=[A,B,C,D] in row-major order.
function trans(M,h){let [a,b,c,d]=M;return [a+h*c,b+h*d,c,d]}
function bend(M,p){let [a,b,c,d]=M;return [a,b,c-p*a,d-p*b]}
function rear(x,n,lo=8,hi=13){
 let M=[1,0,0,1],P=0;
 for(let j=lo;j<=hi;j++){
    let u=n[(j>>1)-4],p=(j&1?-1:1)*x[j]*(u-1);
    P+=p/u;M=bend(M,p);
    if(j<hi)M=trans(M,x[16+j]/(j&1?1:u));
 }
 return {M,P};
}
function left(M,h){let [a,b,c,d]=M;return [a,b+h*a,c,d+h*c]}
function inverse(fix,orig,gap1,t5,gap2,t6,gap3,t7,n,c9,c10,offset=0.,force=0){
 const D=fix[23]-gap1;
 let E=fix[23]+fix[24]+fix[25]+fix[26]+fix[27]+fix[28]+fix[29]-gap1-t5-gap2-t6-gap3-t7;
 let [A,B,C,H]=trans(left(orig.M,D),fix[29]-E);
 const [l,m,r]=n,U=t5/l,V=t6/m,W=t7/r,a=gap2,h=gap3;
 let p9=-(l-1)*c9,p10=(m-1)*c10;
 const [K,b,z,d]=trans(bend(trans(bend([1,U,0,1],p9),a),p10),V);
 if(!(B>0&&b>0&&h>0&&E>0))return {roots:[],area:false};
 let p8=K/b-A/B,q8=h/b+W/B;
 let p11=d/b+1/h,q11=1/(h*b);
 let p12=1/h+1/W,q12=b/h+B/W;
 let p13=1/W-H/B,q13=1/(B*W);
 let p0=(p8+p9)/l+(p10+p11)/m+(p12+p13)/r;
 let X=q11/m+q13/r,Y=q8/l+q12/r,top=p0-2*Math.sqrt(X*Y);
 let u0=orig.P+offset,disc=(p0-u0)*(p0-u0)-4*X*Y;
 let y0=Math.sqrt(Y/X),roots=[];
 let eligible=disc>=0&&p0>u0;
 const vs=force?[force]:(eligible?[2*Y/(p0-u0+Math.sqrt(disc)),(p0-u0+Math.sqrt(disc))/(2*X)]:[]);
 for(let y of vs){
    let c8=(p8-q8/y)/(l-1),c11=-(p11-q11*y)/(m-1),c12=(p12-q12/y)/(r-1),c13=-(p13-q13*y)/(r-1);
    roots.push({y,c:[c8,c9,c10,c11,c12,c13],g:[gap1,t5,gap2,t6,gap3,t7,E],n});
 }
 return {roots,y0,top,deficit:u0-top,eligible,area:true,formula:[p0,X,Y],end:E};
}
function check(x,n,R=[6.60968613567,7.49354461325,8.99640371191],guard=0.){
 const h=[5.54678282,...R,9.01460375],e=Array(7);
 let cap=0;
 function s(c,r){
   let v=1-(c*r)**2;
   return v>0?r*r*c/(1+Math.sqrt(v)):NaN;
 }
 for(let j=7;j<=13;j++){
   let r=Math.min(h[(j>>1)-3],h[((j+1)>>1)-3]);
   cap=Math.max(cap,Math.abs(x[j]*h[(j>>1)-3]));
   e[j-7]=x[16+j] + s(x[j+1],r)-s(x[j],r) -(j%2?0:1);
 }
 return {cap,e,slack:Math.min(...e),passed:cap<1.&&Math.min(...e)>guard};
}
function set(fix,t){
 let u=fix.slice();u.splice(8,6,...t.c);u.splice(23,7,...t.g);return u;
}
function confirm(fix,q,orig){
 let u=set(fix,q),s=rear(u,q.n);
 let v=trans(left(s.M,u[23]-fix[23]),u[29]-fix[29]);
 let err=Math.max(...v.map((v,i)=>Math.abs(v-orig.M[i])));
 return {err,delta:s.P-orig.P}
}
function gen(seed) {
  let i=seed;
  function u(){i=(Math.imul(1664525,i)+1013904223)>>>0;return (i+.5)/4294967296}
  return u;
}
function chart(data,n,seed,num=25000,regime=0){
 let rng=gen(seed);let {fix,N,select}=data;
 let orig=rear(fix,N),reached=0,real=0,capped=0,passed=0,top=[],best=-1e9,roots=0;
 let err=0,primary=0;const rad=[6.60968613567,7.49354461325,8.99640371191];
 const pick=()=>select[Math.floor(select.length*rng())];
 for(let i=0;i<num;i++) {
   let m=n[1]||pick(),r=n[2]||pick(),k=[n[0],m,r];
   let l=.00035+1.2*rng()**3,t=2.00006+1.5*rng()**3,a=.00035+2.9*rng()**2,v=2.00006+4.4*rng()**1.4;
   let h=.15+8*rng(),w=2.00006+3.2*rng()**1.8;
   let c9=regime==0?-.085+.226*rng():.018+.128*rng();
   let c10=rng()<.75?c9-a*.018+(rng()-.35)*.04:(rng()-.5)*.25;
   if(a+v+w+t+l+h>17.91||Math.abs(c10)>.1334)continue;
   let p=inverse(fix,orig,l,t,a,v,h,w,k,c9,c10);
   if(!p.area)continue;
   reached++;if(!p.eligible)continue;
   real++;
   for(let q of p.roots){
     roots++;let y=set(fix,q),r0=check(y,k,rad);
     if(!(r0.cap<1))continue;
     capped++;
     if(r0.slack>best)best=r0.slack;
     if(!r0.passed)continue;
     let v=confirm(fix,q,orig);if(v.err>1e-9||Math.abs(v.delta)>1e-9)throw Error('inversion');
     err=Math.max(err,v.err);primary=Math.max(primary,Math.abs(v.delta));
     passed++;top.push({...q,slack:r0.slack,cap:r0.cap});
   }
 }
 top.sort((a,b)=>b.slack-a.slack);
 return {n,seed,num,regime,reached,real,roots,capped,passed,best,err,primary,top};
}
// Standalone diagnostic for a single physical E3 / E4 contact.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function front(a,ns,th,w) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5){if(a[k]!==a[6]||a[k+16]!==0)throw Error('missing joint');continue}
   const j=c.length,h=k%2===0?k>>1:-1,g=h<0?1:ns[h][1],p=a[k]*(g-m);
   c.push(a[k]);t.push(a[16+k]);n.push(h<0?1:ns[h][w]);plate.push(h);
   C-=p*A; D-=p*B;
   if(j===5){a0=A;b0=B}
   if(j>=5){U-=p*X; X+=U*t[j]/g}
   A+=C*t[j]/g;B+=D*t[j]/g;m=g;
 }
 const xp=-X/U,ef=-1/C;
 const trace=(u,v,r)=>{
   const dstx=a[32]*u,dsty=a[32]*v;
   let x0=dstx/a0,y0=(dsty-b0*sn/co)/a0;
   for(let rep=0;rep<13;rep++) {
     let x=x0,y=y0,z=0,i=0,j=sn,k=co,op=sn*y0,one=1;
     let hx=1,hy=0,hz=0,ix=0,iy=0,iz=0,bx=0,by=1,bz=0,ux=0,uy=0,uz=0;
     let ok=true;
     for(let q=0;q<c.length;q++) {
       const f=c[q],aa=z-0.5*f*(x*x+y*y+z*z),bb=k-f*(i*x+j*y+k*z);
       const root=Math.sqrt(bb*bb+2*f*aa);
       let L=bb>0?-2*aa/(bb+root):(bb-root)/f;
       x+=L*i;y+=L*j;z+=L*k;op+=one*L;
       if(q>0 && plate[q-1]>=0)r[5+plate[q-1]]=L;
       const nx=-f*x,ny=-f*y,nz=1-f*z,ca=nx*i+ny*j+nz*k,e=one/n[q],ct=Math.sqrt(1-e*e*(1-ca*ca)),g=ct-e*ca;
       const I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
       if(!(ca>0 && ct>0 && K>0 && (q===0 || L>=0)))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
       if(q<=5) {
         hx+=L*ix;hy+=L*iy;hz+=L*iz;
         bx+=L*ux;by+=L*uy;bz+=L*uz;
         const l1=(hx*nx+hy*ny+hz*nz)/ca,l2=(bx*nx+by*ny+bz*nz)/ca;
         hx-=i*l1;hy-=j*l1;hz-=k*l1;bx-=i*l2;by-=j*l2;bz-=k*l2;
         if(q===5) {
           const ex=dstx-x,ey=dsty-y;
           if(ex*ex+ey*ey>4e-25) {
             const det=hx*by-bx*hy;
             x0+=(by*ex-bx*ey)/det;y0+=(hx*ey-hy*ex)/det;
             ok=false;break;
           }
         }
         ix=e*ix-g*f*hx;iy=e*iy-g*f*hy;iz=e*iz-g*f*hz;
         ux=e*ux-g*f*bx;uy=e*uy-g*f*by;uz=e*uz-g*f*bz;
         const m1=(I*ix+J*iy+K*iz)/ct,m2=(I*ux+J*uy+K*uz)/ct;
         ix-=nx*m1;iy-=ny*m1;iz-=nz*m1;ux-=nx*m2;uy-=ny*m2;uz-=nz*m2;
       }
       if(q===6){
          r[0]=x;r[1]=y;r[2]=I;r[3]=J;r[4]=z;return r;
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     const last=-z/k;
     r[0]=x+i*last;r[1]=y+j*last;r[2]=i;r[3]=j;r[4]=op+last;return r;
   }
   throw Error('aim');
 };
 const ray=(x,y)=>trace(x,y,new Float64Array(13));
 const chief=ray(0,0),width=[ray(0,1)[3]-ray(0,-1)[3],ray(1,0)[2]-ray(-1,0)[2]];
 const R=Math.hypot(xp,chief[1]),wl=[.0004861327,.0005875618,.0006562725][w];
 function phase(r) {
   const x=r[0]-chief[0],y=r[1]-chief[1],h=x*r[2]+y*r[3],k=(x*x+y*y-h*h)/R;
   return 2*Math.PI*(r[4]-chief[4]-h+k/(1+Math.sqrt(1-k/R)))/wl;
 }
 return {trace,ray,phase,ef,xp,chief,width,wl};
}
function bundle(T,n=3){
  const {fix,ids,ab,wg}=T;
  const ns=ids.map(k=>wg[k]),al=ids.map(k=>ab[k]);
  const groups=[];
  let ref=rear(fix,T.N,8,13);
  let A=1,C=0,m=1;
  for(let k=0;k<=7;k++){
    if(k===5)continue;
    let h=k%2===0?ns[k>>1][1]:1;
    C-=fix[k]*(h-m)*A;
    if(k<7)A+=fix[k+16]*C/h;
    m=h;
  }
  let fields=[0,10,20,30];
  for(let f of fields){
    const arr=[];
    for(let w=0;w<3;w++){
       const s=front(fix,ns,f,w);
       const emit=(u,v,weight)=>{
          let raw=s.ray(u,v);
          let tau=0;for(let j=0;j<4;j++)tau+=raw[5+j]*al[j][w];
          arr.push({x:raw[0],y:raw[1],z:raw[4],i:raw[2],j:raw[3],w,tau,weight,chief:!u&&!v});
       };
       emit(0,0,1.);
       for(let r of [.56,1.])for(let i=0;i<=n;i++)emit(Math.sin(i*Math.PI/n)*r,Math.cos(i*Math.PI/n)*r,(i==0||i==n?.5:1.)*(r<1?1.85:.55));
    }
    groups.push(arr);
  }
  return {A,C,ref,groups,fields,fix};
}
// The spherical rear inverse uses actual refracted input, not a virtual ray.
function rearGlass(T,k){
 const keys=[...k,T.ids[7]];
 return {g:keys.map(v=>T.wg[v]),al:keys.map(v=>T.ab[v])};
}
function pack(x){return [...x.slice(8,15).map(c=>100*c),...x.slice(23,31)]}
function systemZ(T,B,S,z){
 const x=B.fix.slice(),g=S.g;
 let A=B.A,C=B.C;
 for(let i=0;i<7;i++)x[i+8]=z[i]*.01;
 for(let i=0;i<8;i++)x[i+23]=z[i+7];
 A+=C*x[23];
 for(let k=8;k<15;k++){
   let n=g[(k-8)>>1][1],p=x[k]*(n-1)*(k%2?-1:1);
   C-=p*A;A+=C*x[k+16]/(k%2?1:n);
 }
 if(!(A>.001))return null;
 x[15]=(C+1/23.52000999997)/((1-g[3][1])*A);
 return x;
}
function fast(B,S,x){
 const {groups,fields}=B,{g,al}=S;
 let r=[],con=[],R=[0,0,0,0],dist=[],avg=0,stops=0,minCos=1;
 for(let t=0;t<4;t++){
   const arr=groups[t],M=arr.length;let ybar=0,weight=0;
   let V=new Float64Array(2*M);
   for(let j=0;j<M;j++){
     let o=arr[j],w=o.w,x0=o.x,y=o.y,z=o.z-x[23],i=o.i,d=o.j,l=Math.sqrt(1-i*i-d*d),n=1;
     for(let k=8;k<16;k++){
       let h=(k-8)>>1,n1=k%2?1:g[h][w],c=x[k];
       let u=z-.5*c*(z*z+x0*x0+y*y),b=l-c*(x0*i+y*d+z*l);
       let D=b*b+2*c*u;if(!(D>1e-11))return null;
       let ci=Math.sqrt(D),U=b>0?-2*u/(b+ci):(b-ci)/c;
       x0+=U*i;y+=U*d;z+=U*l;
       let ratio=n/n1,D2=1-ratio*ratio*(1-D);if(!(D2>1.e-11))return null;
       let ct=Math.sqrt(D2),p=ct-ratio*ci;
       minCos=Math.min(minCos,ci,ct);
       i=i*ratio-p*c*x0;d=d*ratio-p*c*y;l=l*ratio+p*(1-c*z);
       if(!(l>.005))return null;
       R[h]=Math.max(R[h],x0*x0+y*y);
       z-=x[k+16];n=n1;
     }
     x0-=z*i/l;y-=z*d/l;
     if(t&&o.chief&&w==1)dist.push(y/(23.52000999997*Math.tan(fields[t]*Math.PI/180))-1);
     V[2*j]=x0;V[2*j+1]=y;
     ybar+=o.weight*y;weight+=o.weight;
   }
   ybar/=weight;
   for(let j=0;j<M;j++){
      let scale=Math.sqrt(arr[j].weight/(4*weight));
      r.push(scale*V[2*j],scale*(V[2*j+1]-ybar));
   }
 }

 const sag=(c,r)=>c*r*r/(1+Math.sqrt(1-c*c*r*r));
 R=R.map(q=>Math.sqrt(q)*1.000009+.000102);
 for(let k=8;k<16;k++)con.push(1-Math.abs(x[k])*R[(k-8)>>1]-.0002);
 if(Math.min(...con)<-.000199)return null;
 for(let k=7;k<15;k++){
   let j=(k-8)>>1,r=Math.min(j<0?5.54678281843496:R[j],R[(k-7)>>1]);
   let T=x[16+k],E=T+sag(x[k+1],r)-sag(x[k],r);
   con.push(T-(k%2?.0003:2.00006),E-(k%2?.0003:1.00006));
 }
 for(let h of dist)con.push((.019998-h)*10,(.019998+h)*10);
 con.push(79.99988-x.slice(16,32).reduce((v,w)=>v+w,0));
 let loss=r.reduce((q,t)=>q+t*t,0);
 return {loss,um:Math.sqrt(loss)*1000,r,con,slack:Math.min(...con),R,dist,minCos};
}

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
function probe(T,B,p,steps=48){
 let S=rearGlass(T,p.keys),u=set(T.fix,p),z=pack(u);
 let evalz=y=>{let x=systemZ(T,B,S,y);return x?fast(B,S,x):null};
 let w=correct(evalz,z,steps);
 if(!w)return {failed:true};
 return {start:w.raw.um,end:w.r.um,slack:w.r.slack,dist:w.r.dist,best:w.best?.[1].um,count:w.count,
         failed:w.failed,checks:w.checks,path:w.path,z:w.z,zb:w.best?.[0],rb:w.best?.[1].slack};
}
// Standalone diagnostic for a single physical E3 / E4 contact.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function system(a,ns,th,w,bounds) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5){if(a[k]!==a[6]||a[k+16]!==0)throw Error('missing joint');continue}
   const j=c.length,h=k%2===0?k>>1:-1,g=h<0?1:ns[h][1],p=a[k]*(g-m);
   c.push(a[k]);t.push(a[16+k]);n.push(h<0?1:ns[h][w]);plate.push(h);
   C-=p*A; D-=p*B;
   if(j===5){a0=A;b0=B}
   if(j>=5){U-=p*X; X+=U*t[j]/g}
   A+=C*t[j]/g;B+=D*t[j]/g;m=g;
 }
 const xp=-X/U,ef=-1/C;
 const trace=(u,v,r)=>{
   const dstx=a[32]*u,dsty=a[32]*v;
   let x0=dstx/a0,y0=(dsty-b0*sn/co)/a0;
   for(let rep=0;rep<13;rep++) {
     let x=x0,y=y0,z=0,i=0,j=sn,k=co,op=sn*y0,one=1;
     let hx=1,hy=0,hz=0,ix=0,iy=0,iz=0,bx=0,by=1,bz=0,ux=0,uy=0,uz=0;
     let ok=true;
     for(let q=0;q<c.length;q++) {
       const f=c[q],aa=z-0.5*f*(x*x+y*y+z*z),bb=k-f*(i*x+j*y+k*z);
       const root=Math.sqrt(bb*bb+2*f*aa);
       let L=bb>0?-2*aa/(bb+root):(bb-root)/f;
       x+=L*i;y+=L*j;z+=L*k;op+=one*L;
       if(q>0 && plate[q-1]>=0)r[5+plate[q-1]]=L;
       const nx=-f*x,ny=-f*y,nz=1-f*z,ca=nx*i+ny*j+nz*k,e=one/n[q],ct=Math.sqrt(1-e*e*(1-ca*ca)),g=ct-e*ca;
       const I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
       if(!(ca>0 && ct>0 && K>0 && (q===0 || L>=0)))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
       if(q<=5) {
         hx+=L*ix;hy+=L*iy;hz+=L*iz;
         bx+=L*ux;by+=L*uy;bz+=L*uz;
         const l1=(hx*nx+hy*ny+hz*nz)/ca,l2=(bx*nx+by*ny+bz*nz)/ca;
         hx-=i*l1;hy-=j*l1;hz-=k*l1;bx-=i*l2;by-=j*l2;bz-=k*l2;
         if(q===5) {
           const ex=dstx-x,ey=dsty-y;
           if(ex*ex+ey*ey>4e-25) {
             const det=hx*by-bx*hy;
             x0+=(by*ex-bx*ey)/det;y0+=(hx*ey-hy*ex)/det;
             ok=false;break;
           }
         }
         ix=e*ix-g*f*hx;iy=e*iy-g*f*hy;iz=e*iz-g*f*hz;
         ux=e*ux-g*f*bx;uy=e*uy-g*f*by;uz=e*uz-g*f*bz;
         const m1=(I*ix+J*iy+K*iz)/ct,m2=(I*ux+J*uy+K*uz)/ct;
         ix-=nx*m1;iy-=ny*m1;iz-=nz*m1;ux-=nx*m2;uy-=ny*m2;uz-=nz*m2;
       }
       if(bounds&&q>=7){
          let l=(q+1)>>1;bounds[l]=Math.max(bounds[l],Math.sqrt(x*x+y*y));
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     const last=-z/k;
     r[0]=x+i*last;r[1]=y+j*last;r[2]=i;r[3]=j;r[4]=op+last;return r;
   }
   throw Error('aim');
 };
 const ray=(x,y)=>trace(x,y,new Float64Array(13));
 const chief=ray(0,0),width=[ray(0,1)[3]-ray(0,-1)[3],ray(1,0)[2]-ray(-1,0)[2]];
 const R=Math.hypot(xp,chief[1]),wl=[.0004861327,.0005875618,.0006562725][w];
 function phase(r) {
   const x=r[0]-chief[0],y=r[1]-chief[1],h=x*r[2]+y*r[3],k=(x*x+y*y-h*h)/R;
   return 2*Math.PI*(r[4]-chief[4]-h+k/(1+Math.sqrt(1-k/R)))/wl;
 }
 return {trace,ray,phase,ef,xp,chief,width,wl};
}

function finite(a,ns,al,num=4){
  const rr=[0,0,0,0,0,0,0,0];
  let samples=0,spread=0,flux=1,dist=0,front=0,off=0;let A=0,B=0,C=0,H=0,T=0;
  for(let field of [0,10,20,30]){
    const v=[];
    for(let w=0;w<3;w++){
      const s=system(a,ns,field,w,rr);
      const axis=s.chief;let t=0,ws=0;
      if(w==1&&field)dist=Math.max(dist,Math.abs(axis[1]/(s.ef*Math.tan(field*Math.PI/180))-1));
      for(let i=0;i<2;i++){
        let r=i===0?.48:1.;
        for(let j=0;j<=num;j++){
           let ang=j*Math.PI/num,l=s.ray(r*Math.sin(ang),r*Math.cos(ang));
           let ob=0;
           for(let k=0;k<8;k++)ob+=l[5+k]*al[k][w];
           let wt=(j===0||j===num?.5:1)*(i===0?2:1);
           let uz=Math.sqrt(1-l[2]**2-l[3]**2);
           v.push([l[0],l[1],l[2]/uz,l[3]/uz,wt]);samples++;
           t+=wt*Math.exp(-ob);ws+=wt;
        }
      }
      flux=Math.min(flux,t/ws);
    }
    let m=0,Y=0,L=0;
    for(let r of v){m+=r[4];Y+=r[1]*r[4];L+=r[3]*r[4]}
    Y/=m;L/=m;
    for(let [x,y,i,j,w]of v){
       y-=Y;j-=L;
       A+=w*(x*x+y*y);B+=w*(x*i+y*j);C+=w*(i*i+j*j);T+=w;
    }
  }
  let r=rr.slice(4,7).map(q=>q*1.000009+.000102);
  let ack=check(a,null,r);
  return {samples,r,clearance:ack.slack,cap:ack.cap,dist,bulk:flux,geoUm:1000*Math.sqrt(A/T),
     optUm:1000*Math.sqrt(Math.max(0,(A-B*B/C)/T)),common:-B/C,
     preliminary:ack.passed&&dist<.02&&rr[7]<9.014604};
}
function bench(T,rows,steps=45){
 let B=bundle(T,3),D=bundle(T,10);
 let summary=[],i=0;
 for(let p of rows){
   let S=rearGlass(T,p.keys);
   let row=probe(T,B,p,steps);
   let z=row.zb||row.z,detail;
   if(z){
      let x=systemZ(T,B,S,z),check=fast(D,S,x);
      let {fix,ids,wg,ab}=T;
      let keys=[...ids.slice(0,4),...p.keys,ids[7]];
      let v=finite(x,keys.map(k=>wg[k]),keys.map(k=>ab[k]),10);
      detail={phys:x,spread:check?.um,minimum:check?.slack,cos:check?.minCos,independent:v};
   }
   summary.push({idx:i++,keys:p.keys,...row,detail});
 }
 return summary;
}
function tailTest(T,report){
 let fixed={keys:T.ids.slice(4,7),c:T.fix.slice(8,14),g:T.fix.slice(23,30)};
 let joint=report.cases.flatMap(p=>p.top);
 let rows=[fixed,...joint,...joint.map(p=>({...fixed,keys:p.keys}))];
 return bench(T,rows);
}

const report=JSON.parse(fs.readFileSync("runs/w5_turn.json","utf8"));
console.log(JSON.stringify({rows:tailTest(inputs(),report)}));
