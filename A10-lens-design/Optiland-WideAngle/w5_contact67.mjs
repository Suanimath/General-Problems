// Work from Optiland-WideAngle. No score from here is an entry.
import fs from 'node:fs';
import {inputs,table,bendZ as oldZ,unwrapped as oldOPD} from './w5_rotation.mjs';
// For the search only. At angle steps >=1 concentrate d-line chiefs
// around the outer distortion turning point. Full angular scan at replay.
function focusedS(a,ns,env,step){
   if(!(step>0))return;
   const add=deg=>system(a,ns,deg,1,env,true);
   if(step<1){for(let t=step;t<30;t+=step)if(t%10!==0)add(t);return}
   for(let t of [2,5,7.5,12.5,15,17.5,22.5,24,25,26,26.75,27.25,27.625,27.875])add(t);
   for(let t=28;t<30;t+=.125)add(t);
}
// Normalised physical coordinates for E3/E4 and E6/E7 joints with aperture on the joint.
// Keep the catalogue fixed for every reported point.
const EFs=23.52001,Fs=3.800002;
function bendZ(x) {
 return [...x.slice(0,16).filter((q,i)=>i!==6&&i!==12&&i!==15).map(c=>100*c),
         ...x.slice(16,31).filter((q,i)=>i!==5&&i!==11),x[31]];
}
function physicalZ(z,ns,E=EFs,F=Fs){
 let a=new Float64Array(37);
 let pos=0;
 for(let k=0;k<15;k++)a[k]=(k===6?a[5]:k===12?a[11]:.01*z[pos++]);
 for(let k=0;k<15;k++)a[k+16]=(k===5||k===11?0:z[pos++]);
 a[31]=z[pos++];
 let A=1,B=0,C=0,D=1,n=1;
 for(let k=0;k<=15;k++){
    if(k===5||k===11)continue;
    let m=k%2===0?ns[k>>1][1]:1;
    if(k===15)a[15]=(C+1/E)/((1-n)*A);
    let p=(m-n)*a[k];
    C-=p*A;D-=p*B;
    if(k===6){
       a[32]=A*E/(2*F);a[33]=.5;a[34]=1;a[35]=A;a[36]=B;
    }
    A+=a[k+16]*C/m;B+=a[k+16]*D/m;n=m;
 }
 return a;
}
function mechanics(a,env,E=EFs){
 let {h,dist,walk}=env;
 let b=h.map(v=>Math.sqrt(v)*1.000010+.000120),R=[],safe=[],peak=[];
 for(let j=0;j<16;j+=2){
   let r=Math.max(b[j],b[j+1]);R.push(r,r);
 }
 let radius=Math.max(R[4],R[7]);R.fill(radius,4,8);R.fill(Math.max(R[10],R[13]),10,14);
 for(let j=0;j<16;j++)if(j!==6&&j!==12){
   safe.push(.999954-a[j]*R[j],.999954+a[j]*R[j]);
   if(j==5){
      safe.pop();safe.pop();
      for(let k of [4,5,7])safe.push(.999954-a[5]*b[k]);
   }
 }

 function sag(i,r) {
    let u=a[i]*r,d=1-u*u;
    if(d<.00005)peak.push(i);
    return u*r/(1+Math.sqrt(Math.max(d,.00005)));
 }
 let ttl=0;
 for(let i=0;i<16;i++){
    ttl+=a[i+16];if(i==5||i==11||i==15)continue;
    let r=Math.min(R[i],R[i+1]);
    safe.push(a[i+16]-(i%2?.0003:2.00006),a[i+16]+sag(i+1,r)-sag(i,r)-(i%2?.0003:1.00006));
 }
 safe.push(a[31]-12.00006,79.99988-ttl);
 for(let v of dist)safe.push((.019998-v)*15.,(.019998+v)*15.);
 return {con:safe,slack:Math.min(...safe),R,dist,walk,peak};
}
// Standalone diagnostic for a pair of physical contacts.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function system(a,ns,th,w,env,chiefOnly=false) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5||k===11){if(a[k]!==a[k+1]||a[k+16]!==0)throw Error('missing joint');continue}
   const j=c.length,h=k%2===0?k>>1:-1,g=h<0?1:ns[h][1],p=a[k]*(g-m);
   c.push(a[k]);t.push(a[16+k]);n.push(h<0?1:ns[h][w]);plate.push(h);
   C-=p*A; D-=p*B;
   if(j===5){a0=A;b0=B}
   if(j>=5){U-=p*X; X+=U*t[j]/g}
   A+=C*t[j]/g;B+=D*t[j]/g;m=g;
 }
 const xp=-X/U,ef=-1/C;
 const shot=new Float64Array(16);const trace=(u,v,r)=>{if(env)env.launched++;
   const dstx=a[32]*u,dsty=a[32]*v;
   let x0=dstx/a0,y0=(dsty-b0*sn/co)/a0;
   for(let rep=0;rep<13;rep++) {
     if(env)env.aimed++;let walk=Infinity,x=x0,y=y0,z=0,i=0,j=sn,k=co,op=sn*y0,one=1;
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
       if(!(ca>0 && ct>0 && K>0 && (q===0 || (env?L>=-2.:L>=0))))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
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
       if(env){
          if(q)walk=Math.min(walk,L);
          let id=q+(q>5)+(q>10);shot[id]=x*x+y*y;
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     if(env){
       for(let f=0;f<16;f++)env.h[f]=Math.max(env.h[f],shot[f]);
       env.walk=Math.min(env.walk,walk);
     }
     const last=-z/k;
     r[0]=x+i*last;r[1]=y+j*last;r[2]=i;r[3]=j;r[4]=op+last;return r;
   }
   throw Error('aim');
 };
 const ray=(x,y)=>trace(x,y,new Float64Array(13));
 const chief=ray(0,0),width=chiefOnly?null:[ray(0,1)[3]-ray(0,-1)[3],ray(1,0)[2]-ray(-1,0)[2]];
 const R=Math.hypot(xp,chief[1]),wl=[.0004861327,.0005875618,.0006562725][w];
 function phase(r) {
   const x=r[0]-chief[0],y=r[1]-chief[1],h=x*r[2]+y*r[3],k=(x*x+y*y-h*h)/R;
   return 2*Math.PI*(r[4]-chief[4]-h+k/(1+Math.sqrt(1-k/R)))/wl;
 }
 if(env&&th&&w===1)env.dist.push(chief[1]/(ef*Math.tan(th*Math.PI/180))-1);
 return {trace,ray,phase,ef,xp,chief,width,wl};
}
function env0(){return {h:new Array(16).fill(0),dist:[],walk:100.,launched:0,aimed:0}}
function objective(z,S,N,n,m,ledger=null,spread=0){
 let {ns,al}=S;
 let a=physicalZ(z,ns),env=env0(),p;
 try{
   p=snap(a,ns,al,N,n,m,env);
   if(spread)for(let i=spread;i<30;i+=spread)if(i%10)system(a,ns,i,1,env);
 }catch(e){
   if(ledger)ledger.rejected++;
   return null;
 }finally{
   if(ledger){ledger.calls++;ledger.pupil+=env.launched;ledger.aims+=env.aimed}
 }
 return {...mechanics(a,env),...p,loss:p.score,um:p.score};
}
function gauss(n){
 const pairs=[];
 for(let k=1;k<=n;k++){
   let t=Math.cos(Math.PI*(k-.25)/(n+.5)),d;
   for(let j=0;j<10;j++){
      let p0=1,p1=t;
      for(let a=2;a<=n;a++){
        let p=((2*a-1)*t*p1-(a-1)*p0)/a;p0=p1;p1=p;
      }
      d=n*(p0-t*p1)/(1-t*t);t-=p1/d;
   }
   pairs.push([(1+t)*.5,1/((1-t*t)*d*d)]);
 }
 return pairs;
}
function cardinal(t,A){
 let w=new Float64Array(A.length);
 for(let i=0;i<A.length;i++){
   let u=1.;
   for(let k=0;k<A.length;k++)if(i!=k)u*=(t-A[k])/(A[i]-A[k]);
   w[i]=u;
 }
 return w;
}
const registry=new Map();
function lattice(N,j,axis,n,m){
 const key=[N,j,axis,n,m].join();
 if(registry.has(key))return registry.get(key);
 let h=j/(N-1),tau=Math.acos(h);
 const A=gauss(n).map(x=>x[0]),B=gauss(m).map(x=>x[0]);
 let w=new Float64Array(n*m),disk=0,overlap=0;
 let s=Array.from({length:N},(_,k)=>2*k/(N-1)-1);
 for(let i=0;i<N;i++){
   let t=Math.acos(Math.min(1,Math.abs(s[i]+h)+h)),st=Math.sin(t);
   let p=cardinal(t/tau,A);
   let c=new Float64Array(m);
   for(let k=0;k<N;k++){
      if(s[i]*s[i]+s[k]*s[k]>1.)continue;
      disk++;
      if(i+j>=N||s[i+j]*s[i+j]+s[k]*s[k]>1.)continue;
      let y=s[k]/st;
      if(axis===0)y=Math.abs(y);
      else y=(1+y)*.5;
      let r=cardinal(y,B);
      for(let l=0;l<m;l++)c[l]+=r[l];
      overlap++;
   }
   for(let a=0;a<n;a++)for(let b=0;b<m;b++)w[a*m+b]+=p[a]*c[b];
 }

 let Z=Array.from(w).reduce((a,v)=>a+Math.max(1.e-15,v),0.);
 const pts=[];
 for(let sign of [1,-1])for(let a=0;a<n;a++)for(let b=0;b<m;b++){
    let t=A[a]*tau,y=Math.sin(t)*(axis===0?B[b]:2*B[b]-1);
    let x=(Math.cos(t)-h)*sign;
    let v=Math.max(1.e-15,w[a*m+b])*overlap/(2*Z*disk);
    let p=axis===0?[y,x-h,y,x+h,v]:[x-h,y,x+h,y,v];
    pts.push(p);
 }
 registry.set(key,pts);return pts;
}
function transmit(ray,al,w){
 let y=0;for(let i=0;i<8;i++)y+=al[i][w]*ray[5+i];
 return Math.exp(-.5*y);
}
function snap(a,ns,al,N=256,n=4,m=5,stats=null){
 let sum=0,flux=1,mtf=[],r=[],dims=[];
 const disk=lattice(N,0,0,n,m);
 for(let theta of [0,10,20,30]){
   let waves=[0,1,2].map(w=>system(a,ns,theta,w,stats));
   let lens=waves.map((S,w)=>{
      let r=new Float64Array(13),E=0;
      for(let o of disk){
        S.trace(o[0],o[1],r);
        let v=transmit(r,al,w);E+=o[4]*v*v;
      }
      flux=Math.min(flux,E);
      return E;
   });
   for(let j of [0,1]){
      let re=0,im=0,en=0,phase=[],bs=[];
      for(let w=0;w<3;w++){
          let S=waves[w],L=20*S.wl*(N-1)/Math.abs(S.width[j]),lo=Math.floor(L),f=L-lo;
          let reg=-40*Math.PI*(S.chief[1-j]-waves[1].chief[1-j]);
          let u=new Float64Array(13),v=new Float64Array(13);
          dims.push(lo);
          for(let g=0;g<2;g++)for(let p of lattice(N,lo+g,j,n,m)){
             S.trace(p[0],p[1],u);S.trace(p[2],p[3],v);
             let h=p[4]*(g?f:1-f)*transmit(u,al,w)*transmit(v,al,w)/(3*lens[w]);
             let q=reg+(S.width[j]>0?-1:1)*(S.phase(u)-S.phase(v));
             re+=h*Math.cos(q);im+=h*Math.sin(q);en+=h;phase.push(q);bs.push(h);
          }
      }

      let M=Math.hypot(re,im),ang=Math.atan2(im,re),c=2*(2-en-M);
      if(!(c>0))throw Error('quadrature');
      mtf.push(M);sum+=(1-M)**2/8;
      r.push((1-en)*1/Math.sqrt(8));
      for(let k=0;k<phase.length;k++)r.push(Math.sqrt(c*bs[k]/8)*Math.sin(.5*(phase[k]-ang)));
   }
 }
 if(stats)stats.pupil+=12*(5+n*m*18);
 return {score:sum,flux,mtf,r,dims};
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
// Rotate both adjacent-lag square-root residuals onto their probability
// direction. Keep the length of each wavelength block, but remove the
// artificial angular speed due to sqrt(f). Continuous at lag crossings.
function compressed(phase,amp,blend,ang,c,r){
 let k=phase.length/6;
 for(let u=0;u<3;u++){
    let v=2*u*k,f=blend[u],p=Math.sqrt(1-f),q=Math.sqrt(f),m0=r.length,aa=0,bb=0;
    for(let i=0;i<k;i++){
        let a=Math.sqrt(c*amp[v+i]/8)*Math.sin(.5*(phase[v+i]-ang)),
            b=Math.sqrt(c*amp[v+k+i]/8)*Math.sin(.5*(phase[v+k+i]-ang));
        let y=p*a+q*b;
        aa+=a*a+b*b;bb+=y*y;r.push(y);
    }
    if(aa>1.e-32&&bb>1.e-32){
       let h=Math.sqrt(aa/bb);
       for(let i=m0;i<r.length;i++)r[i]*=h;
    }else if(aa>1.e-32)throw Error('antipode');
 }
}
// A single signed radius and the cosine to the field axis, even in x.
// Negative radius maps to the simultaneous opposite pupil coordinate.
function moment(n,m,beta,opt=0){
 let u=1+Math.sqrt(1-beta*beta);
 let q=Array.from({length:2*n},(_,k)=>Math.cos(Math.PI*(k+.5)/(2*n)));
 let g=Array.from({length:m},(_,k)=>Math.cos(Math.PI*(k+.5)/m));
 let points=[];
 for(let j=0;j<n;j++){
    let z=q[j]/u,r=2*z/(1+beta*beta*z*z);
    for(let v of g)points.push([r*Math.sqrt(1-v*v),r*v]);
 }
 function vec(x,y){
    let r=Math.sqrt(x*x+y*y),w=cardinal(u*r/(1+Math.sqrt(1-beta*beta*r*r)),q);
    let v=cardinal(r?y/r:0.,g),out=new Float64Array(n*m);
    for(let k=0;k<n;k++)for(let a=0;a<m;a++)
         out[k*m+a]=w[k]*v[a]+w[2*n-1-k]*v[m-1-a];
    return out;
 }
 let cache=new Map();
 function operator(N,j,axis,n1,m1){
    let key=[N,j,axis,n1,m1].join();
    if(cache.has(key))return cache.get(key);
    let arr=lattice(N,j,axis,n1,m1);
    let G=[],H=[];
    let flip=axis===1&&j!==0;
    for(let i=0;i<(flip?arr.length/2:arr.length);i++){
      let [x,y,z,w,t]=arr[i],a=vec(x,y),b=vec(z,w);
      let v=new Float64Array(n*m),p=new Float64Array(n*m);
      for(let k=0;k<n*m;k++){v[k]=a[k]+b[k];p[k]=a[k]-b[k]}
      G.push([v,p,t*(flip?2:1)]);
    }
    cache.set(key,G);return G;
 }
 return {vec,points,operator};
}

function analytic(a,ns,al,H,N=256,n=6,m=8,stats=null){
 const r=[],mtf=[],dims=[];
 let score=0,flux=1;
 for(let theta of [0,10,20,30]){
    let waves=[],Z=[];
    for(let w=0;w<3;w++){
       let S=system(a,ns,theta,w,stats);waves.push(S);
       let W=new Float64Array(H.points.length),A=W.slice(),v=new Float64Array(13);
       for(let k=0;k<W.length;k++){
          S.trace(H.points[k][0],H.points[k][1],v);
          W[k]=S.phase(v);A[k]=Math.log(transmit(v,al,w));
       }
       let E=0;for(let [q,p,b]of H.operator(N,0,0,n,m))E+=b*Math.exp(dot(q,A));
       flux=Math.min(flux,E);Z.push({W,A,E});
    }
    for(let j of [0,1]){
       let re=0,im=0,en=0,phase=[],amp=[],blend=[];
       for(let w=0;w<3;w++){
          let S=waves[w],{W,A,E}=Z[w],L=20*S.wl*(N-1)/Math.abs(S.width[j]),lo=Math.floor(L),f=L-lo;
          let reg=-40*Math.PI*(S.chief[1-j]-waves[1].chief[1-j]);
          dims.push(lo);blend.push(f);
          for(let g=0;g<2;g++)for(let [q,p,t]of H.operator(N,lo+g,j,n,m)){
             let h=t*(g?f:1-f)*Math.exp(dot(q,A))/(3*E);
             let phi=reg+(S.width[j]>0?-1:1)*dot(p,W);
             re+=h*Math.cos(phi);if(!j)im+=h*Math.sin(phi);en+=h;
             phase.push(phi);amp.push(h);
          }
       }
       let M=Math.hypot(re,im),ang=Math.atan2(im,re),c=2*(2-en-M);
       if(!(c>0))throw Error('amplitude exceeds unity');
       mtf.push(M);score+=(1-M)**2/8;
       r.push((1-en)*1/Math.sqrt(8));
       if(j&&re<=0)throw Error('negative sagittal');
       compressed(phase,amp,blend,ang,c,r);
    }
 }
 return {r,mtf,dims,score,flux};
}function verify(cfg){
 let sets=Object.values(cfg.states);
 let refs=sets.map(({phys,ns,al})=>snap(phys,ns,al,256,6,8));
 let rows=[];
 for(let key of cfg.basis){
   let H=moment(...key),runs=[];
   for(let j=0;j<sets.length;j++){
      let {phys,ns,al}=sets[j];
      let r=analytic(phys,ns,al,H),q=refs[j];
      let dm=Math.max(...q.mtf.map((a,i)=>Math.abs(a-r.mtf[i])));
      runs.push([r.score-q.score,dm,Math.abs(r.flux-q.flux),r.score]);
   }
   rows.push([key,runs]);
 }
 return {refs:refs.map(q=>[q.score,q.flux]),rows};
}function judgeZ(z,S,H,ledger,res=[6,8],interval=2.5){
 let env=env0();
 try{
    let a=physicalZ(z,S.ns),d=analytic(a,S.ns,S.al,H,256,...res,env);
    focusedS(a,S.ns,env,interval);
    let p=mechanics(a,env);
    return {...p,...d,loss:d.score,um:d.score};
 }catch(e){ledger.rejected++;return null}
 finally{ledger.rays+=env.launched;ledger.aims+=env.aimed;ledger.calls++}
}
function design(S,H,z,steps,lam=.0000005,cap=.35,res=[6,8],interval=2.5){
 let book={calls:0,rays:0,aims:0,rejected:0},t=Date.now();
 let check=y=>judgeZ(y,S,H,book,res,interval);
 let out=correct(check,z,steps,lam,cap);
 if(!out)return {rc:1,book};
 let checkZ=y=>{
    if(!y)return null;
    let env=env0(),a=physicalZ(y,S.ns);
    // Search-model diagnostics only, including the actual mechanical constraints
    // and extra fields for the chief ray.
    try{
      let val=snap(a,S.ns,S.al,256,6,8,env);
      for(let i=.125;i<30;i+=.125)if(i%10!==0)system(a,S.ns,i,1,env);
      let c=mechanics(a,env);
      return {value:val.score,flux:val.flux,slack:c.slack,dist:Math.max(...c.dist.map(Math.abs)),walk:c.walk,
              tmax:c.peak.length,phys:Array.from(a)};
    }catch(e){return {error:e.message}}
 };
 return {rc:0,initial:out.raw.score,score:out.r.score,min:out.r.slack,
            z:out.z,zsafe:out.best?.[0],path:out.path,book,grad:out.checks,
            detail:checkZ(out.z),safe:checkZ(out.best?.[0]),ms:Date.now()-t};
}
function transferX(S,J,patch){
 let ns=S.ns.map(x=>x.slice()),al=S.al.map(x=>x.slice()),a=Array.from(S.phys);
 for(const [k0,t0] of Object.entries(patch)){
   let k=+k0,t=typeof t0==='string'?[J.wg[t0],J.ab[t0]]:t0;
   let n=ns[k][1],m=t[0][1],ratio=(n-1)/(m-1);
   if(k==2)throw Error("fixed E3");
   if(k!=3&&k!=6)a[2*k]*=ratio;
   if(k!=5)a[2*k+1]*=ratio;
   a[16+2*k]*=m/n;
   ns[k]=t[0].slice();al[k]=t[1].slice();
 }
 return {phys:Array.from(physicalZ(bendZ(a),ns)),ns,al};
}
function at(S,J,patch,f=1.){
 let p={};
 for(let [j,k]of Object.entries(patch)){
    let beta=(v,w)=>v.map((u,i)=>u+f*(w[i]-u));
    p[j]=[beta(S.ns[j],J.wg[k]),beta(S.al[j],J.ab[k])];
 }
 return transferX(S,J,p);
}
// Unwrapped residual for the transport across real glass changes.
// Preserve the colour registration at the common image plane in addition to OPD.
function unwrapped(z,S,H,spread=1.5,ledger=null){
 let env=env0(),p=new Float64Array(13),a=physicalZ(z,S.ns),r=[];
 try{
    for(let t of [0,10,20,30]){
       let ray=[0,1,2].map(k=>system(a,S.ns,t,k,env));
       for(let w=0;w<3;w++){
          let R=ray[w],V=R.chief;
          let y0=-(V[1]-ray[1].chief[1])*R.width[0]*Math.PI/R.wl;
          for(let [x,y]of H.points){
             R.trace(x,y,p);
             r.push((R.phase(p)+y*y0)*.00195/Math.sqrt(H.points.length));
          }
       }
    }
    focusedS(a,S.ns,env,spread);
    let q=mechanics(a,env);
    return {...q,r,a};
 }catch(e){if(ledger)ledger.rejected++;return null}
 finally{if(ledger){ledger.calls++;ledger.rays+=env.launched;ledger.aims+=env.aimed}}
}
function move(T,S,J,H,steps=8,regular=2.e-7,cap=.50,spread=1.5){
 let D=transferX(S,T,J),book={rays:0,aims:0,rejected:0,calls:0};
 let base=unwrapped(bendZ(S.phys),S,H,spread,book);
 let cost=y=>{
    let q=unwrapped(y,D,H,spread,book);
    if(!q)return null;
    let r=q.r.map((t,i)=>t-base.r[i]),loss=dot(r,r);
    return {...q,r,loss,um:loss};
 };
 let q=correct(cost,bendZ(D.phys),steps,regular,cap);
 if(!q)return {rejected:true,book};
 D.phys=Array.from(q.r.a);
 return {state:D,book,z:q.z,path:q.path,loss:q.r.loss,slack:q.r.slack,walk:q.r.walk,grad:q.checks};
}
function coords(n,al){
 let [f,d,c]=n;
 return [5/(d-1),50*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1),...al];
}
function spectral(q){
 let u=5/q[0],d=1+u,v=q[1]/50,w=q[2]/1350;
 return [[d+u*(w+.7*v),d,d+u*(w-.3*v)],q.slice(3)];
}
function materialBasis(T){
 let out=[],used=new Set();
 for(let [k,n]of Object.entries(T.wg)){
    let a=T.ab[k];if(!a||Math.max(...a)>=.022)continue;
    let v=coords(n,a),key=v.map(x=>x.toFixed(11)).join();
    if(!used.has(key)){out.push({key:k,q:v});used.add(key)}
 }
 return out;
}
function sample(T,S,slots=[1,3],span=.5,order=[7,9,.8],resolution=[6,8],mode='otf'){
 let L=moment(...order),z=bendZ(S.phys),J=[],D=[],book={calls:0,aims:0,rays:0,rejected:0};
 let fn=(y,s)=>mode=='otf'?judgeZ(y,s,L,book,resolution,span):unwrapped(y,s,L,span,book);
 let q=fn(z,S),r=Float64Array.from(q.r),g=q.con,ss=slots.map(k=>coords(S.ns[k],S.al[k]));
 if(!q)throw Error('anchor');
 for(let k=0;k<z.length+slots.length*6;k++){
    let d=k-z.length,h=d<0?.000001:((d%6)<3?.000001:.0000003),p;
    for(let sgn of [1,-1]){
       if(d<0){
          let a=z.slice();a[k]+=h;
          p=fn(a,S);
       }else{
          let i=Math.floor(d/6),v=ss[i].slice();v[d%6]+=h;
          let X=transferX(S,T,{[slots[i]]:spectral(v)});
          p=fn(bendZ(X.phys),X);
       }
       if(p)break;h=-h;
    }
    if(!p||p.r.length!=r.length)throw Error('differential');
    J.push(Float64Array.from(p.r,(v,i)=>(v-r[i])/h));
    D.push(Float64Array.from(g,(v,i)=>(p.con[i]-v)/h));
 }

 let H=J.map(l=>J.map(v=>dot(l,v))),c=J.map(v=>mode=='otf'?dot(v,r):0);
 let A=g.map((_,i)=>D.slice(0,z.length).map(x=>x[i])),B=g.map((_,i)=>D.slice(z.length).map(x=>x[i]));
 return {S,z,slots,ss,g,A,B,c,H,base:mode=='otf'?dot(r,r):0,book,span,order,resolution,mode};
}
function form(sys,ridge){
 let {H,c,A,B,z,base,g}=sys,n=z.length;
 let J=H.slice(0,n).map((a,i)=>a.slice(0,n).map((v,k)=>v+(k===i?ridge:0.)));
 let L=chol(J.map(a=>a.slice()));if(!L)throw Error('hessian');
 let U=A.map(w=>triangular(L,w)),s=U.map(u=>Math.max(1.e-10,Math.sqrt(dot(u,u))));
 let R=U.map((u,i)=>u.map(v=>v/s[i]));
 let X=[c.slice(0,n),...H.slice(n).map(q=>q.slice(0,n))].map(a=>triangular(L,a));
 let h=[[base,...c.slice(n)],...H.slice(n).map((u,i)=>[c[i+n],...u.slice(n)])];
 // Scores are squared norms. c is J'r. Only the first cross term gets factor two.
 let K=h.map((a,i)=>a.map((v,j)=>v-dot(X[i],X[j])));
 let V=B.map((b,i)=>[g[i],...b].map((v,j)=>(v-dot(U[i],X[j]))/s[i]));
 
 function inner(d){
    let y=Float64Array.from(c.slice(0,n),(v,i)=>-v-dot(H[i].slice(n),d));
    let g1=g.map((v,i)=>v+dot(B[i],d));
    let ans=dualstep(J,y,g1,A,0);
    if(!ans)throw Error('dual');
    let vec=[1,...d],mu=ans.mu;
    let pred=dot(vec,K.map(t=>dot(t,vec))),stat=0,gap=0,complement=0;
    for(let i of ans.active)pred-=s[i]*mu[i]*dot(V[i],vec);

    for(let i=0;i<A.length;i++){
       let v=g1[i]+dot(A[i],ans.d);
       gap=Math.min(v,gap);
       complement=Math.max(complement,Math.abs(mu[i]*v));
    }
    for(let i=0;i<n;i++){
       let v=dot(J[i],ans.d)-y[i];
       for(let j of ans.active)v-=A[j][i]*mu[j];
       stat=Math.max(stat,Math.abs(v));
    }
    let active=ans.active.filter(j=>mu[j]>1.e-11).sort((i,j)=>i-j);
    let dual=Array.from(mu,(v,i)=>v*s[i]);
    let coeff=new Float64Array(vec.length),bump=0,primal=base+dot(c.slice(n),d);
    for(let i=0;i<n;i++)primal+=ans.d[i]*(dot(J[i],ans.d)-2*y[i]);
    for(let i=0;i<d.length;i++)primal+=d[i]*(c[n+i]+dot(d,H[n+i].slice(n)));
    for(let j of ans.active){
       for(let k of ans.active)bump+=dual[j]*dual[k]*dot(R[j],R[k]);
       for(let k=0;k<vec.length;k++)coeff[k]-=2*dual[j]*V[j][k];
    }
    coeff[0]-=bump;
    let lower=dot(vec,K.map(t=>dot(t,vec)))+dot(coeff,vec);
    return {mu:Array.from(mu),pred,stat,gap,complement,active,lower,primal,coeff:Array.from(coeff),d:Array.from(ans.d),size:Math.max(...Array.from(ans.d,Math.abs)),it:ans.it};
 }
 function patch(active){
    if(!active.length)return K;
    let F=chol(active.map(k=>active.map(i=>dot(R[k],R[i])+(k===i?1.e-12:0))));
    if(!F)throw Error('patch');
    let W=K.map((_,i)=>triangular(F,active.map(k=>V[k][i])));
    return K.map((a,i)=>a.map((t,j)=>t+dot(W[i],W[j])));
 }
 return {inner,patch,K};
}
function pricePair(K,S,cat,num=50,penalty=0.){
 const left=cat.map(a=>a.q.map((v,i)=>v-S[0][i]));
 const right=cat.map(a=>a.q.map((v,i)=>v-S[1][i]));
 function local(v,k){
    let a=0;for(let i=0;i<6;i++)a+=v[i]*(2*K[0][i+k]+dot(K[i+k].slice(k,k+6),v));
    return a+penalty*dot(v,v);
 }
 const B=Float64Array.from(right,u=>local(u,7));
 let best=[],cut=Infinity;
 for(let i=0;i<left.length;i++){
    let d=left[i],a=K[0][0]+local(d,1);
    let t=K.slice(7).map(v=>2*dot(v.slice(1,7),d));
    for(let j=0;j<right.length;j++){
       let u=right[j],p=a+B[j]+u[0]*t[0]+u[1]*t[1]+u[2]*t[2]+u[3]*t[3]+u[4]*t[4]+u[5]*t[5];
       if(p<cut){
          best.push({p,i,j});
          if(best.length>=2*num){best.sort((a,b)=>a.p-b.p);best.length=num;cut=best[num-1].p}
       }
    }
 }
 return best.sort((a,b)=>a.p-b.p).slice(0,num).map(a=>({...a,ids:[cat[a.i].key,cat[a.j].key],d:[...left[a.i],...right[a.j]]}));
}
// At each point get a dual-feasible affine support of the sensitivity value
// function minus the Schur quadratic. Applies to a fixed local optical model.
function cut(sys,cat,ridge=3.e-7,limit=180,kbest=8){
 let model=form(sys,ridge),L=sys.ss.length*6;
 if(L!==12)throw Error('pair only');
 let start=Date.now(),n=cat.length;
 const {K}=model;
 let a=cat.map(q=>q.q.map((v,i)=>v-sys.ss[0][i]));
 let b=cat.map(q=>q.q.map((v,i)=>v-sys.ss[1][i]));
 let block=(x,u)=>dot(x,x.map((z,i)=>2*K[0][u+i]+dot(K[u+i].slice(u,u+6),x)));
 let p=b.map(q=>block(q,7));
 let base=new Float64Array(n*n),bound=new Float64Array(n*n),active=new Int32Array(n*n);
 let top=[],pairs=n*n,pivots=[],covered=0,cutoff=Infinity,work=0;
 let live=0;
 for(let i=0;i<n;i++){
    let x=a[i],c=K[0][0]+block(x,1),t=K.slice(7).map(v=>2*dot(v.slice(1,7),x));
    for(let j=0;j<n;j++){
       let r=i*n+j;
       bound[r]=base[r]=c+p[j]+dot(t,b[j]);
       active[live++]=r;
    }
 }

 let cand=model.inner(new Array(12).fill(0)),stat={maxStat:0,primalNeg:0,comp:0,gap:0},seen=new Set(),floor=null;
 let invalid=0,debts=[];
 for(let it=0;it<limit;it++){
    let l=cand.coeff.slice(1,7),u=cand.coeff.slice(7);
    let lq=a.map(t=>dot(t,l)+cand.coeff[0]),uq=b.map(t=>dot(t,u));
    let kept=0,min=Infinity,jj=-1;work+=live;
    for(let q=0;q<live;q++){
       let k=active[q],i=(k/n)|0,j=k-i*n;
       let val=Math.max(bound[k],base[k]+lq[i]+uq[j]);
       if(val>cutoff+1.e-12)continue;
       bound[k]=val;
       active[kept++]=k;
       if(val<min){min=val;jj=k}
    }
    live=kept;
    if(!live||min>=cutoff-1.e-13){floor=live?min:cutoff;break}
    if(it+1>=limit){floor=min;break}
    if(seen.has(jj))throw Error('duplicate pivot');
    seen.add(jj);
    let i=(jj/n)|0,j=jj-i*n;
    cand=model.inner([...a[i],...b[j]]);
    let gap=Math.abs(cand.primal-cand.lower);
    stat.maxStat=Math.max(stat.maxStat,cand.stat);
    stat.primalNeg=Math.min(stat.primalNeg,cand.gap);stat.comp=Math.max(stat.comp,cand.complement);stat.gap=Math.max(stat.gap,gap);
    pivots.push([live,min,cand.primal,i,j]);
    let anchor={...cand,ids:[cat[i].key,cat[j].key],bound:min,idx:jj};
    if(cand.lower+1.e-10<min)throw Error('dual lower envelope');
    if(cand.gap< -1.e-7||cand.stat>1.e-7||gap>1.e-8){
        invalid++;debts.push(cand.lower);
    }else{
        top.push(anchor);top.sort((v,w)=>v.primal-w.primal);
        top=top.slice(0,kbest);
        if(top.length===kbest)cutoff=top[kbest-1].primal;
    }
    bound[jj]=Infinity;covered++;
 }
 return {n,pairs,live,ridge,stat,pivots,top,covered,work,floor,invalid,debt:invalid?Math.min(...debts):null,elapsed:Date.now()-start};
}
// For each group keep all table points inside finitely many supporting
// half-spaces in the same coordinates as the displacement. These include
// extinction in each spectral band. Finite supports give an outer relaxation.
function normals(cat,seed=422,count=90){
 let scales=[1,2,2,160,420,450],planes=[],id=2;
 let rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 function add(z){
   let lo=1e9,hi=-1e9;
   for(let t of cat){let v=dot(t.q,z);lo=Math.min(lo,v);hi=Math.max(hi,v)}
   planes.push([z,lo],[z.map(x=>-x),-hi]);
 }
 for(let i=0;i<6;i++){
   let z=scales.map((s,k)=>k===i?s:0);
   add(z);
   for(let j=0;j<i;j++)for(let sg of [-1,1]){
      let y=z.slice();y[j]=sg*scales[j];add(y)
   }
 }
 for(let i=0;i<count;i++){
   let pos=i%4;
   let z=scales.map((s,k)=>(pos==1&&k>=3||pos==2&&k<3)?0:s*(rng()-.5));
   add(z);
 }
 return planes;
}
function eliminate(sys,cols,open,polys,opts={}){
 const n=sys.z.length;
 let order=Array.from({length:n},(_,i)=>i),I=k=>sys.slots.indexOf(k),idx=k=>n+6*I(k);
 const alpha=opts.scaling||[1,1,1,.01,.005,.005];
 let aug=[...open,...cols],f=n+open.length*6;
 for(let k of aug)for(let i=0;i<6;i++)order.push(idx(k)+i);
 let scale=order.map((_,i)=>i<n||i>=f?1:alpha[(i-n)%6]);
 let H=order.map((k,a)=>order.map((l,b)=>sys.H[k][l]*scale[a]*scale[b]));
 let c=order.map((k,a)=>sys.c[k]*scale[a]);

 let g=sys.g.slice(),A=[],B=[];
 for(let i=0;i<g.length;i++){
  let t=sys.A[i].concat(sys.B[i]),v=order.map((k,l)=>t[k]*scale[l]);
  A.push(v.slice(0,f));B.push(v.slice(f))
 }
 for(let j=0;j<open.length;j++){
    let p=open[j],q=sys.ss[I(p)];
    for(let [row,b]of polys){
       let a=new Array(f).fill(0);
       for(let s=0;s<6;s++)a[n+j*6+s]=row[s]*alpha[s];
       A.push(a);B.push(new Array(cols.length*6).fill(0));g.push(dot(row,q)-b);
    }
 }
 return {base:sys.base,c,H,A,B,g,z:[...sys.z,...new Array(open.length*6).fill(0)],ss:cols.map(k=>sys.ss[I(k)]),
         free:open,order,scale,slots:cols};
}
function priceRest(sys,T,cat,free,ridge=1.e-7,num=12,count=120,columns=[1,3]){
 let planes=normals(cat,947,count),pack=eliminate(sys,columns,free,planes);
 let sol=cut(pack,cat,ridge,160,num);
 let by={};
 for(let v of sol.top){
    for(let j=0;j<free.length;j++){
       let p=free[j],q0=sys.ss[sys.slots.indexOf(p)];
       let pred=q0.map((f,i)=>{let k=sys.z.length+6*j+i;return f+v.d[k]*pack.scale[k]});
       let best=null,price=Infinity;
       for(let t of cat){
          let d=0;for(let i=0;i<6;i++)d+=Math.pow((t.q[i]-pred[i])/pack.scale[sys.z.length+i],2);
          if(d<price){best=t;price=d}
       }
       (v.guess??=[]).push([p,pred,best.key,price])
    }
 }
 return {...sol,columns,free,count,nfaces:planes.length};
}function restrict(sys,T,assign){
 let n=sys.z.length;
 let d=sys.slots.flatMap((k,i)=>{
    if(!(k in assign))return [0,0,0,0,0,0];
    let key=assign[k],g=coords(T.wg[key],T.ab[key]);
    return g.map((t,j)=>t-sys.ss[i][j]);
 });
 let z=new Array(n).fill(0).concat(d),v=sys.H.map(row=>dot(row,z));
 return {...sys,c:sys.c.map((a,i)=>a+v[i]),
   base:sys.base+2*dot(z,sys.c)+dot(z,v),g:sys.g.map((a,i)=>a+dot(d,sys.B[i]))};
}
function paired(sys,T,cat,lock,free=[5,6],ridge=3.e-7,keep=6,max=150){
 let model=eliminate(restrict(sys,T,lock),free,[],[]);
 let out=cut(model,cat,ridge,max,keep);
 return Object.assign(out,{lock,free});
}
function retreat(T,sys,v,keys,H,steps=16,lm=1.e-6,spread=1.,radius=.5,mode=1){
 let S=sys.S,D=transferX(S,T,keys),z=bendZ(D.phys).map((x,i)=>x+v[i]);
 const stats={calls:0,rays:0,aims:0,rejected:0},tic=Date.now();
 let ref=unwrapped(sys.z,S,H,spread,stats);
 let fn=x=>{
   let q=unwrapped(x,D,H,spread,stats);if(!q)return null;
   let r=q.r.map((v,i)=>v-mode*ref.r[i]),loss=dot(r,r);
   return {...q,r,loss,um:loss};
 };
 let p=correct(fn,z,steps,lm,radius);
 if(!p)return {rc:1,stats};
 let h=judgeZ(p.z,D,H,stats,[6,8],.5);
 D.phys=Array.from(p.r.a);
 return {rc:0,stats,grad:p.checks,keys,z:p.z,raw:p.raw.loss,final:p.r.loss,h:h&&[h.score,h.flux,h.slack],s:p.r.slack,
         path:p.path,S:D,ms:Date.now()-tic};
}// Fully corrective conditional gradient on a product of 6-D spectra hulls.
// Every current point is an actual Cartesian convex combination. Evaluate
// the geometry QP again at every line-search step when contacts change.
function extHull(sys,T,cat,opts={}){
 const {ridge=3e-7,penalty=5e-7,scale=[1,.24,.27,.018,.012,.014],limit=100,
        tol=3e-11,filter=null,seed=null}=opts;
 let t0=Date.now(),nz=sys.z.length,
     H=sys.H.map((r,i)=>r.map((v,k)=>i===k&&i>=nz?v+penalty/(scale[(i-nz)%6]**2):v)),
     form0={...sys,H},m=form(form0,ridge),n=sys.slots.length,d0=sys.ss;
 const name=(k)=>Array.isArray(k)?k[0]:k;
 let lists=sys.slots.map((v,j)=>{
   let bound=filter?.[v],fixed=opts.fix?.[v],L=cat.filter(t=>{
      if(fixed)return t.key===fixed;
      let nd=1+5/t.q[0],V=50/t.q[1];
      return !bound||nd>=bound[0]&&nd<=bound[1]&&V>=bound[2]&&V<=bound[3];
   });
   return L.map(t=>({v:t.q.map((x,i)=>x-d0[j][i]),id:t.key}));
 });
 let W=lists.map((L,j)=>{
   if(!opts.fix?.[sys.slots[j]]&&seed?.[j])return seed[j].map(([id,w])=>{let a=L.find(q=>q.id===id);if(!a)throw Error(id);return {...a,w}});
   let v=Infinity,k=null;for(let a of L){let q=dot(a.v,a.v);if(q<v){v=q;k=a}}
   if(!k)throw Error('empty list');return [{...k,w:1}];
 });
 let evals=0,changes=0,invalid=0,err=0,work=0,full=0;
 function normalize(){
   for(let j=0;j<W.length;j++){
      W[j]=W[j].filter(v=>v.w>1.e-12);
      let total=W[j].reduce((q,s)=>q+s.w,0);
      for(let a of W[j])a.w/=total;
      W[j].sort((a,b)=>b.w-a.w);
   }
 }
 function spectral0(){
    return W.flatMap(g=>g[0].v.map((_,i)=>g.reduce((w,t)=>w+t.w*t.v[i],0)));
 }
 function value(d){
   let y=m.inner(d);evals++;
   if(y.gap< -1.e-7||y.stat>1.e-7||Math.abs(y.lower-y.primal)>1.e-8)invalid++;
   let z=[1,...d],g=m.K.slice(1).map((v,j)=>2*dot(z,v)+y.coeff[j+1]);
   return {g,y,d,val:y.primal};
 }
 let track=[],current=value(spectral0()),done=false,dualgap=Infinity,lastLower=-Infinity;

 for(let it=0;it<=limit;it++){
    let {g,y,d,val}=current;
    let pick=null,benefit=0,away=0;dualgap=0;
    for(let j=0;j<n;j++){
       let u=g.slice(6*j,6*j+6),base=dot(u,d.slice(6*j,6*j+6)),lo=base;
       work+=lists[j].length;
       for(let z of lists[j]){
          let w=dot(u,z.v);lo=Math.min(lo,w);
          if(base-w>benefit){pick=[j,z];benefit=base-w}
       }
       dualgap+=base-lo;
       for(let z of W[j])away=Math.max(away,Math.abs(dot(z.v,u)-base));
    }
    // This lower bound uses only the (nonnegative) multiplier supplied by
    // the last geometry solve. Keep the primal gap as an additional check.
    lastLower=Math.max(lastLower,y.lower-dualgap);
    track.push([val,dualgap,away,evals,y.gap,W.map(v=>v.length)]);
    if(dualgap<tol||val-lastLower<tol){done=true;break}
    if(it===limit||!pick)break;
    let [j,z]=pick,idx=W[j].findIndex(w=>w.id===z.id);
    if(idx<0&&away<Math.max(benefit*3.,tol)){W[j].push({...z,w:0});idx=W[j].length-1}
    let cols=[],map=[];
    for(let a=0;a<n;a++){
       for(let l=1;l<W[a].length;l++){
          let col=d.map(()=>0);
          for(let i=0;i<6;i++)col[a*6+i]=W[a][l].v[i]-W[a][0].v[i];
          cols.push(col);map.push([a,l]);
       }
    }
    let dw=W.map(ar=>ar.map(()=>0)),step=1,go=0,dir=d.map(()=>0);
    if(cols.length){
       let P=m.patch(y.active).slice(1).map(v=>v.slice(1)),V=cols.map(v=>P.map(row=>dot(v,row)));
       let s=V.map((a,k)=>Math.sqrt(Math.max(1e-28,dot(cols[k],a))));
       let Q=chol(cols.map((v,i)=>V.map((w,l)=>dot(v,w)/(s[i]*s[l])+(i===l?2e-11:0))));
       if(Q){
          let a=triangular(Q,triangular(Q,cols.map((v,i)=>-.5*dot(v,g)/s[i])),true);
          for(let i=0;i<a.length;i++){
             let [b,k]=map[i],v=a[i]/s[i];
             dw[b][k]+=v;dw[b][0]-=v;
             for(let m=0;m<d.length;m++)dir[m]+=v*cols[i][m];
          }
          for(let b=0;b<W.length;b++)for(let i=0;i<W[b].length;i++)if(dw[b][i]<0)
            step=Math.min(step,-W[b][i].w/dw[b][i]);
          go=-dot(dir,g);
       }
    }

    if(go*step<Math.min(benefit*.01,1.e-14)){
       if(idx<0){idx=W[j].length;W[j].push({...z,w:0})}
       dw=W.map((a,k)=>a.map((t,i)=>k===j?Number(i===idx)-t.w:0));
       dir=d.map((w,k)=>Math.floor(k/6)===j?z.v[k%6]-w:0);
       let G=m.patch(y.active).slice(1).map(r=>r.slice(1));
       step=Math.min(1.,benefit/(2*Math.max(1e-30,dot(dir,G.map(r=>dot(dir,r))))));
       go=benefit;full++;
    }
    let trial=null;
    for(let back=0;back<12;back++){
       trial=value(d.map((x,i)=>x+step*dir[i]));
       if(trial.val<=val-.001*go*step+1e-16)break;
       step*=.5;trial=null;
    }
    if(!trial){normalize();break}
    if(trial.y.active.join()!=current.y.active.join())changes++;
    for(let a=0;a<W.length;a++)for(let b=0;b<W[a].length;b++)W[a][b].w+=step*dw[a][b];
    normalize();current=trial;
 }
 let re=spectral0();err=Math.max(...re.map((v,i)=>Math.abs(v-current.d[i])));
 return {...current,dualgap,done,lastLower,err,track,evals,changes,full,work,invalid,elapsed:Date.now()-t0,
    args:opts,lists:lists.map(x=>x.length),weights:W.map(z=>z.map(t=>[t.id,t.w]))};
}
// A trust-region SQP on a product of joint spectrum hulls. Residual
// compression is applied only to the search. Every scored state needs a
// catalogue lock and a physical, independent read-back.
function steer(T,S,opts={}){
 const {order=[5,7,.8],mode="otf",res=[5,6],cols=[1,3,4,6],iter=12,cap=.65,
      w=1,base=null,scale=[1,.24,.27,.018,.012,.014],support=null,limit=28,
      spread=1,trials=7,reg=1e-6,step=1,penalty=1.,mu0=.000005,clamp=null,
      sub=null,alpha=null,central=false,healing=true}=opts;
 let cat=materialBasis(T),H=moment(...order),ledger={calls:0,rays:0,aims:0,rejected:0,grad:0,back:0,socs:0,hulls:0,inner:0,price:0,invalid:0};
 let first=Date.now(),path=[],seed=support,lm=reg,initial=S,history=[];
 let ref=base;
 function evaluate(x,P){
    let v=mode==="otf"?judgeZ(x,P,H,ledger,res,spread):unwrapped(x,P,H,spread,ledger);
    if(!v)return null;
    if(ref) v.r=v.r.map((u,i)=>u-w*ref[i]);
    // Before normalising, use a smooth barrier only on selected physical quantities.
    if(clamp){
       let a=physicalZ(x,P.ns);
       for(let [i,b,f] of clamp)v.r.push(f*(a[i]-b));
    }
    v.loss=dot(v.r,v.r);
    return v;
 }
 function diff(S,z,r){
    let J=[],A=[],B=[],D=[],n=z.length,g=r.con,ss=cols.map(k=>coords(S.ns[k],S.al[k]));
    for(let i=0;i<n+cols.length*6;i++){
       let h=(i<n||((i-n)%6<3))?1.e-6:3.e-7,plus,minus;
       function at(h){
          if(i<n){let y=z.slice();y[i]+=h;return evaluate(y,S)}
          let t=(i-n)/6|0,u=ss[t].slice();u[(i-n)%6]+=h;
          let v=transferX(S,T,{[cols[t]]:spectral(u)});
          return evaluate(bendZ(v.phys),v);
       }
       plus=at(h);minus=(central||!plus)?at(-h):r;
       let div=2*h;
       if(!plus&&!minus)return null;
       if(!plus){plus=r;div=h}
       if(!minus||minus===r){minus=r;div=h}
       J.push(Float64Array.from(plus.r,(v,j)=>(v-minus.r[j])/div));
       D.push(g.map((v,j)=>(plus.con[j]-minus.con[j])/div));
    }
    for(let i=0;i<g.length;i++){
       let a=[],b=[];
       for(let j=0;j<D.length;j++)(j<n?a:b).push(D[j][i]);
       A.push(a);B.push(b);
    }
    let HH=J.map(x=>J.map(y=>dot(x,y))),c=J.map(x=>dot(r.r,x));ledger.grad++;
    return {S,slots:cols,z,ss,c,g,A,B,J,H:HH,base:r.loss};
 }
 let z=bendZ(S.phys),r=evaluate(z,S),init=r&&[r.loss,r.slack,r.flux];
 if(!r)return {error:"initial",ledger,ms:Date.now()-first};
 let lastS=S,flag="",optSol=null;
 for(let a=0;a<iter;a++){
    let d=diff(S,z,r);
    if(!d){flag="jac";break}
    let ok=false,old=r;
    for(let j=0;j<trials&&!ok;j++){
       let pm=penalty*lm,q=extHull(d,T,cat,{ridge:lm,penalty:pm,scale,limit,tol:Math.max(1e-12,Math.min(2e-9,lm*.0004)),seed,filter:sub});
       ledger.hulls++;ledger.inner+=q.evals;ledger.invalid+=q.invalid;ledger.price+=q.work;
       let y=q.y,v=y.d,mag=Math.max(y.size,...q.d.map((u,i)=>Math.abs(u/scale[i%6])));
       if(mag>cap*2&&j<3){lm*=Math.max(2,Math.min(6,mag/cap));continue}
       if(!Number.isFinite(mag)){flag="mag";break}
       let sd=1,t=Math.min(cap/Math.max(1e-12,mag),step);
       let u=[...v,...q.d],pr=d.J.map((v,i)=>dot(v,r.r)),factor=-dot(pr,u);
       const cost=(x,gg)=>.5*x+gg.reduce((s,h)=>s-mu0*Math.min(0,h),0);
       // Adjust exact L1 merit weights to the geometry QP multipliers.
       let mu=y.mu||[],pen=r.con.map((g,i)=>Math.max(mu0,1.45*(mu[i]||0)));
       const merit=x=>.5*x.loss+x.con.reduce((s,h,i)=>s-pen[i]*Math.min(0,h),0);
       let cost0=merit(r);
       let fn=(t)=>{
          let ids={};
          for(let [i,k] of cols.entries())ids[k]=spectral(d.ss[i].map((w,j)=>w+t*q.d[6*i+j]));
          let D=transferX(S,T,ids),x=bendZ(D.phys).map((h,j)=>h+t*v[j]);
          let p=evaluate(x,D);
          if(p&&healing&&mag*t>.00005){
             let diff=Float64Array.from(p.r,(g,i)=>r.r[i]-g);
             for(let k=0;k<u.length;k++){
                let f=u[k]*t,col=d.J[k];
                for(let m=0;m<diff.length;m++)diff[m]+=f*col[m];
             }
             let n=v.length,hz=d.H.slice(0,n).map(y=>y.slice(0,n));
             let rhs=d.J.slice(0,n).map(col=>dot(diff,col));
             let idx=y.active,ak=idx.map(i=>d.A[i]),b=idx.map(i=>r.con[i]+t*(dot(d.A[i],v)+dot(d.B[i],q.d))-p.con[i]);
             let L=chol(hz.map((g,k)=>g.map((v,m)=>v+(k==m?lm:0))));
             if(L){
                let U=ak.map(row=>triangular(L,row)),sn=U.map(t=>Math.max(1.e-12,Math.sqrt(dot(t,t))));
                let W=U.map((t,i)=>t.map(v=>v/sn[i])),b0=triangular(L,rhs);
                let Q=chol(W.map((a,k)=>W.map((h,l)=>dot(a,h)+(k===l?2.e-11:0))));
                if(Q){
                   let l=triangular(Q,triangular(Q,b.map((v,j)=>v/sn[j]-dot(W[j],b0))),true);
                   for(let j=0;j<W.length;j++)for(let i=0;i<n;i++)b0[i]+=l[j]*W[j][i];
                   let dv=triangular(L,b0,true),bnd=Math.max(...Array.from(dv,Math.abs));
                   if(bnd<Math.max(1.1*t*mag,.001)){
                      let x2=x.map((h,j)=>h+dv[j]),z=evaluate(x2,D);ledger.socs++;
                      if(z&&merit(z)<merit(p)){p=z;x=x2}
                   }
                }
             }
          }
          D.phys=Array.from(physicalZ(x,D.ns));return {D,x,p};
       };
       for(let l=0;l<6;l++){
          let {D,x,p}=fn(t);ledger.back++;
          if(p&&merit(p)<cost0-1.e-9*t*Math.abs(factor)){
             let g=cost0-merit(p),pred=t*factor+Math.max(0,cost0-.5*r.loss)*t;
             let ratio=pred>0?g/pred:0;
             path.push([p.loss,p.slack,p.score,p.flux,q.val,y.gap,t,mag,lm,ratio,q.dualgap,y.active,q.invalid]);
             lastS=S;S=D;r=p;z=x;ok=true;seed=q.weights;optSol=q;
             if(alpha)history.push({S,x,chem:q.weights});
             lm=Math.min(1,Math.max(1.e-10,lm*(t<.28?1.8:t>.74&&ratio>.18?.46:t>=.74?.72:1.)));
             break;
          }
          t*=.5;
       }
       if(!ok)lm*=7;
    }
    if(!ok){flag=flag||'line';break}
 }
 let y=judgeZ(z,S,moment(7,9,.8),ledger,[6,8],1);
 return {init,path,ms:Date.now()-first,ledger,flag,z,S,seed,lm,history,score:y?.score,T:y?.flux,min:y?.slack,
    loss:r.loss,um:optSol?.val,info:optSol&&[optSol.dualgap,optSol.err,optSol.invalid]};
}

function side67(S,w=1){
 const [A,B,C,D,P]=block67(S,w),l=S.ns[4][w],m=S.ns[7][w],p=(1-l)*S.phys[9],q=(m-1)*S.phys[14];
 return [A-B*p,B,C-D*p-q*(A-B*p),D-B*q,P+p/l+q/m];
}
// Target begins inside E5 and ends in E8. The E5 rear and E8 front
// powers are free. Pick x+y from the full length; B fixes the rear
// power. Then A and D recover the two outer powers. Penalty on P.
function sideSolve(ref,n,m,u,v,curv,total,l,z,x,f){
 let [A,B,C,D,P]=ref,b=u/n,e=v/m,j=(m-n)*curv,p=(n-1)*f,Q=b+e-b*e*j,y=total-u-v-x;
 if(x<.0003||y<.0003)return [];
 let a=1-e*j-p*Q,c=-j-p*(1-b*j),d=1-b*j+x*c,h=Q+x*a;
 let r=(h+d*y-B)/(h*y),g=r/(1-m);
 let left=(a+y*(c-r*a)-A)/B,right=(d-r*h-D)/B;
 let t=left/(1-l),w=right/(z-1);
 if(Math.abs(t)>.161||Math.abs(w)>.115||Math.abs(g)>.118)return [];
 return [[x,y,f,curv,g,p/n+j/(n*m)+r/m+left/l+right/z-P,t,w]];
}

// Two neighbouring, positive lenses are reformed into a grey negative
// meniscus and a positive lens with a real shared curved interface. Soft
// limits in this generator must be followed by full optical constraints.
function block67(S,w=1) {
 let a=S.phys,n=1,A=1,B=a[25],C=0,D=1,P=0;
 for(let j=10;j<=13;j++){
   if(j===11&&a[j]===a[j+1]&&a[27]===0)continue;
   let m=j%2===0?S.ns[j>>1][w]:1,p=(m-n)*a[j];
   C-=p*A;D-=p*B;P+=p/(n*m);n=m;
   A+=a[16+j]*C/n;B+=a[16+j]*D/n;
 }
 return [A,B,C,D,P];
}
function solve67(ref,n,m,u,v,curv,total){
 let [A,B,C,D,P]=ref,b=u/n,e=v/m,j=(m-n)*curv,Q=b+e-b*e*j,L=total-u-v;
 // xA+yD-xyC+Q=B. Roots usually differ widely in lens bending.
 let c=L*D-B+Q,a=C,d=A-D-C*L,det=d*d-4*a*c;
 if(det<0)return [];
 let w=-.5*(d+(d>=0?1:-1)*Math.sqrt(det));
 let vals=[];
 for(let x of [w/a,c/w]){
     let y=L-x;
     if(x<-.26||y<-.26)continue;
     let p=(1-e*j-A+y*C)/Q,r=(1-b*j-D+x*C)/Q;
     let f=p/(n-1),g=r/(1-m);
     if(Math.max(Math.abs(f),Math.abs(g))>.13)continue;
     vals.push([x,y,f,curv,g,p/n+j/(n*m)+r/m-P]);
 }
 return vals;
}
function launch67(T,S,count=40000,seed=9021,opts={}){
 let start=Date.now(),book={calls:0,rays:0,aims:0,rejected:0};
 let target=[0,1,2].map(w=>side67(S,w)),a=S.phys,total=a.slice(25,30).reduce((v,b)=>v+b);
 let grey='MISC:Rubin-grey';
 const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
 const sag=(c,r)=>c*r*r/(1+Math.sqrt(Math.max(0,1-c*c*r*r)));
 let ids=opts.ids||materialBasis(T).map(t=>t.key).filter(i=>T.wg[i][1]>=1.54);
 let accepted=[],R=opts.R||8.64,passed=0,shapes=0,positive=0;
 for(let it=0;it<count;it++){
    let id=ids[Math.floor(rng()*ids.length)],n=T.wg[grey][1],m=T.wg[id][1];
    let u=2.00006+5*rng()**3,j=.015+.102*rng(),v=2+.85*sag(j,R)+4.8*rng();
    let x0=.010+(total-u-v-.05)*rng(),f0=-.054+.169*rng();let X=sideSolve(target[1],n,m,u,v,j,total,S.ns[4][1],S.ns[7][1],x0,f0);
    for(let [x,y,f,h,g,dP,l9,l14] of X){
       passed++;
       if(Math.max(Math.abs(f),Math.abs(h),Math.abs(g))>1.012/R)continue;
       let e5=x+sag(f,6.62)-sag(l9,6.62);
       let e6=u+sag(h,R)-sag(f,R),e7=v+sag(g,R)-sag(h,R);
       let e8=y+sag(l14,R)-sag(g,R);
       let gap=Math.min(e5,e6-1,e7-1,e8,x,y,a[24]+sag(l9,6.62)-sag(a[8],6.62)-1,a[30]+sag(a[15],8.88)-sag(l14,8.88)-1);
       if(gap<-.26)continue;
       shapes++;
       if(gap>0)positive++;
       let q={ns:S.ns.slice(),phys:a.slice(),al:S.al.slice()};
       q.ns.splice(5,2,T.wg[grey],T.wg[id]);q.al.splice(5,2,T.ab[grey],T.ab[id]);
       q.phys.splice(9,6,l9,f,h,h,g,l14);q.phys.splice(25,5,x,u,0,v,y);
       let mErr=0,cErr=0;
       for(let w of [0,1,2]){
         let t=side67(q,w);
         for(let z=0;z<4;z++){
           let delta=Math.abs(t[z]-target[w][z]);
           if(w===1)mErr=Math.max(mErr,delta);
           else cErr+=(delta*[1,.06,16,1][z])**2;
         }
       }
       let diff=sag(h,4.4)-sag(f,4.4),a0=Math.sqrt(cErr);
       if(!(mErr<2e-12))throw Error('lost map');
       let price=a0+2.5*Math.abs(dP)+.2*Math.max(0,-gap)-.003*diff;
       accepted.push({S:q,id,it,price,x,y,f,h,g,gap,mErr,a0,dP,diff});
    }
 }
 accepted.sort((a,b)=>a.price-b.price);
 let chosen=new Map(),seen=new Set(),rows=[],tried=0,ok=0,light=0;
 for(let item of accepted){
    let sig=[Math.floor(item.h*180),Math.floor(item.f*150),Math.floor(T.wg[item.id][1]*20),Math.floor(item.x*2)].join();
    if(seen.has(sig))continue;seen.add(sig);
    if(tried++>=(opts.cap||260))break;
    let q=item.S,env=env0(),p=new Float64Array(13),rt=0,v=0,ca=0,ct=0,vv=0;
    try{
       let terms=[],D=0,tiny=0;
       q.phys=Array.from(physicalZ(bendZ(q.phys),q.ns));
       for(let t of [0,10,20,30]){
         let line=[0,1,2].map(w=>system(q.phys,q.ns,t,w,env));
         let dx=0,dy=0,n=0,xc=0,yc=0,k=0;
         for(let w of [1,0,2]){
            let cen=0;
            for(let [X,Y]of [[0,0],[0,.6],[0,-.6],[.6,0],[0,1],[0,-1],[1,0],[.8,.6],[.8,-.6]]){
              line[w].trace(X,Y,p);
              let x=p[0],y=p[1]-line[1].chief[1],c=Math.sqrt(1-p[2]**2-p[3]**2),sx=p[2]/c,sy=p[3]/c;
              let L=p[10],weight=X===0?1:2;
              n+=weight;dx+=weight*y;dy+=weight*sy;
              rt+=weight*(x*x+y*y);v+=weight*(sx*sx+sy*sy);vv+=weight*(sx*x+sy*y);
              if(X===0&&Y===0)cen=L;
              else if(X*X+Y*Y>.98)D+=(L-cen)/60;
            }
         }
         rt-=dx*dx/n;v-=dy*dy/n;vv-=dx*dy/n;ct+=n;
       }
       light++;
       let chk=mechanics(q.phys,env),err=0;
       for(let [k,s]of chk.con.entries())if(s<0)err+=Math.abs(s)*(k<29?1:k<=56?.08:.24);
       let focus=Math.max(-1,Math.min(1,-vv/v));
       let r=Math.sqrt(Math.max(0,rt+2*focus*vv+focus*focus*v)/ct);
       if(!(err<2&&Number.isFinite(r)))continue;
       ok++;
       let rank=r+.04*Math.abs(focus)+.27*err-.006*D+item.price*.065;
       let key=[Math.floor(item.h*75),Math.floor((item.h-item.f)*31),Math.floor(item.x*.85)].join();
       if(!chosen.has(key)||chosen.get(key).rank>rank)
           chosen.set(key,{...item,D,err,focus,r,slack:chk.slack,rank});
    }catch(e){book.rejected++}
    finally{book.calls++;book.rays+=env.launched;book.aims+=env.aimed}
 }
 rows=Array.from(chosen.values()).sort((a,b)=>a.rank-b.rank);
 return {book,ms:Date.now()-start,passed,shapes,positive,count,ids:ids.length,tried:book.calls,ok,light,tgt:target,rows};
}

function shapeFit(S,D,refFn,steps=16,lm=2e-6,cap=.72,f=1,freeze={},geometry=0){
 let h=moment(4,5,.8),book={calls:0,aims:0,rays:0,rejected:0};
 let z0=bendZ(D.phys),ref=refFn(S,h,book);
 let fun=z=>{
   let d=unwrapped(z,D,h,1,book);if(!d)return null;
   let r=d.r.map((v,i)=>v-f*ref.r[i]);
   for(let [k,w]of Object.entries(freeze))r.push(Math.sqrt(w)*(z[k]-z0[k]));
   let loss=dot(r,r);
   return {...d,r,loss,um:loss};
 };
 let p=correct(fun,z0,steps,lm,cap);
 if(!p)return {error:true,book};
 const H=moment(6,7,.8),Z=judgeZ(p.z,D,H,book,[5,6],1);
 return {S:{...D,phys:Array.from(p.r.a)},z:p.z,z0,score:Z?.score,T:Z?.flux,
   min:p.r.slack,loss:p.r.loss,book,path:p.path};
}
function estimate(S,N=256){
 const {phys:a,ns,al}=S;
 function system(a,ns,th,w) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5||k===11){if(a[k]!==a[k+1]||a[k+16]!==0)throw Error('missing joint');continue}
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
function measure(N,field,w,lambdaAlphas=al.map(a=>a[w]),testOffsets=[]) {
 const S=system(a,ns,field,w),b=N*N;
 const raw=new Float64Array(9*b),pt=new Float64Array(13),at=new Float64Array(b);
 const pix=Array.from({length:N},(_,j)=>2*j/(N-1)-1);
 const valid=new Int32Array(b);let count=0,launched=5;
 for(let y=0;y<N;y++)for(let x=Math.floor(N/2);x<N;x++) {
   if(pix[x]*pix[x]+pix[y]*pix[y]>1)continue;
   S.trace(pix[x],pix[y],pt);launched++;
   let i=x+N*y,j=(N-1-x)+N*y,op=0;
   for(let l=0;l<8;l++){op+=pt[l+5]*lambdaAlphas[l];raw[i*9+l]=raw[j*9+l]=pt[l+5]}
   raw[i*9+8]=raw[j*9+8]=S.phase(pt);
   at[i]=at[j]=Math.exp(-op*.5);
   valid[count++]=i;if(j!==i)valid[count++]=j;
 }
 const mu=new Float64Array(8);
 let E=0;
 for(let k=0;k<count;k++){
   const i=valid[k],e=at[i]**2;E+=e;
   for(let l=0;l<8;l++)mu[l]+=e*raw[i*9+l];
 }
 const ref=system(a,ns,field,1).chief;
 const otf=S.width.map((width,axis)=>{
   const inc=axis===0?N:1,L=20*S.wl/Math.abs(width)*(N-1),lag=Math.floor(L),frac=L-lag;
   const reg=-40*Math.PI*(S.chief[1-axis]-ref[1-axis]);
   const gx=new Float64Array(8),gy=new Float64Array(8),gp=new Float64Array(8);
   let re=0,im=0,q=0,z=0,overlap=0;
   for(let j=0;j<2;j++){
     const h=lag+j,t=j?frac:1-frac;
     for(let k=0;k<count;k++) {
       const l=valid[k],r=l+h*inc;if(r>=b||!at[r]||(!axis?false:(l%N+h>=N)))continue;
       const d=(width>0?-1:1)*(raw[l*9+8]-raw[r*9+8])+reg;
       const p=t*at[l]*at[r],x=p*Math.cos(d),y=p*Math.sin(d);
       re+=x;im+=y;q+=p;z+=t*.5*(at[l]-at[r])**2;overlap+=t;
       for(let g=0;g<8;g++){
         const u=.5*(raw[l*9+g]+raw[r*9+g]);
         gx[g]-=x*u;gy[g]-=y*u;gp[g]-=p*u;
       }
     }
   }
   return {lag:L,reg,flat:overlap/count,boundary:1-(q+z)/E,gradient:z/E,envelope:q/E,
      real:re/E,imag:im/E,magnitude:Math.hypot(re,im)/E,
      derivative:Array.from(gx,(u,i)=>[(u+re*mu[i]/E)/E,(gy[i]+im*mu[i]/E)/E,(gp[i]+q*mu[i]/E)/E])};
 });
 function resample(delta){
   let e=0;const d=new Float64Array(b);
   for(let k=0;k<count;k++){
      const i=valid[k];let extra=0;
      for(let g=0;g<8;g++)extra+=delta[g]*raw[i*9+g];
      d[i]=at[i]*Math.exp(-.5*extra);e+=d[i]*d[i];
   }
   return [e/count,...S.width.map((width,axis)=>{
      const inc=axis===0?N:1,L=otf[axis].lag,lag=Math.floor(L),frac=L-lag;
      let re=0,im=0,env=0;
      for(let j=0;j<2;j++) {
        const h=lag+j,t=j?frac:1-frac;
        for(let k=0;k<count;k++) {
          const l=valid[k],r=l+h*inc;if(r>=b||!d[r]||(axis && l%N+h>=N))continue;
          const phase=(width>0?-1:1)*(raw[l*9+8]-raw[r*9+8])+otf[axis].reg,p=t*d[l]*d[r];
          re+=p*Math.cos(phase);im+=p*Math.sin(phase);env+=p;
        }
      }
      return [re/e,im/e,env/e];
   })]
 }
 return {N,field,w,count,launched,T:E/count,meanL:Array.from(mu,x=>x/E),otf,offsets:testOffsets.map(resample)};
}

const sum=a=>a.reduce((x,y)=>x+y,0);
function summary(N) {
 const probes={};
 const raw=[],mtf=[],angles=[],resamples={};
 for(const theta of [0,10,20,30]) {
   let rays=[0,1,2].map(w=>measure(N,theta,w,al.map(x=>x[w]),Object.values(probes).map(arr=>arr.map(x=>x[w]))));
   raw.push(...rays);
   Object.keys(probes).forEach((id,k)=>{
     let a=resamples[id]??={score:0,ideal:0,T:1};
     for (const f of rays)a.T=Math.min(a.T,f.offsets[k][0]);
     for (let t=1;t<=2;t++) {
       let z=[0,1,2].map(i=>sum(rays.map(r=>r.offsets[k][t][i]))/3);
       a.score+=(1-Math.hypot(z[0],z[1]))**2/8;
       a.ideal+=(1-z[2])**2/8;
     }
   });
   for(const ray of rays) delete ray.offsets;

   for (const axis of [0,1]){
      const freq=rays.map(r=>r.otf[axis]),avg=f=>sum(freq.map(f))/3;
      const x=avg(h=>h.real),y=avg(h=>h.imag),M=Math.hypot(x,y),B=avg(h=>h.boundary),I=avg(h=>h.gradient),P=avg(h=>h.envelope-h.magnitude),C=avg(h=>h.magnitude)-M;
      if(Math.abs(B+I+P+C+M-1)>1e-10)throw Error('residual');
      let deriv=freq.map(o=>o.derivative.map(([dx,dy,dq])=>[-(1-M)*(x*dx+y*dy)/(12*M),-(B+I)*dq/12]));
      mtf.push(M);
      angles.push({theta,axis,M,B,I,P,C,mono:avg(h=>h.magnitude),flat:avg(h=>h.flat),deriv});
   }
 }
 const score=f=>sum(angles.map(o=>f(o)**2/8));
 const base=score(o=>1-o.M),slope=al.map((v,i)=>[0,1].map(t=>[0,1,2].map(k=>sum(angles.map(o=>o.deriv[k][i][t])))));
 const weights=['B','I','P','C'].map(k=>sum(angles.map(o=>(1-o.M)*o[k]/8))/base);
 const check=null;
 return {N,base,weights,aligned:score(o=>1-o.mono),flatLimit:score(o=>1-o.flat),envelope:score(o=>o.B+o.I),boundaryAlone:score(o=>o.B),mtf,slopes:slope.map(q=>q.map(sum)),slope,check,resamples,angles,raw}
}

 return summary(N);
}
export {estimate,side67,block67,sideSolve,solve67,shapeFit,launch67,steer,system,env0,judgeZ,mechanics,bendZ,physicalZ};
if(process.argv[1]?.endsWith('w5_contact67.mjs')){
 const opt=process.argv.slice(2),T=inputs(),S=table("KWp3"),i=Number(opt[1]||9);
 const oldRef=(s,h,b)=>oldOPD(oldZ(s.phys),s,h,1,b);
 const log=()=>JSON.parse(fs.readFileSync("runs/w5_contact67.json","utf8"));
 let result;
 if(opt[0]==="audit") result=estimate(log()["g67o"+i].S,Number(opt[2]||128));
 else if(opt[0]==="fit") result=shapeFit(S,log().g67b.rows[i].S,oldRef,32,1e-5,.66,.83);
 else if(opt[0]==="steer"){
    let tag=opt[2]||"g67e",old=log(),r=old[tag+i];
    let cfg={...r.opts};
    if(cfg.mode==="phase")cfg.base=oldRef(S,moment(...cfg.order),null).r;
    result=steer(T,old[(cfg.mode==="phase"?"g67c":"g67e")+i].S,cfg);
 }
 else result=launch67(T,S,190000,1100,{cap:360});
 console.log(JSON.stringify(result));
}
