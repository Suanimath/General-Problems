// Adapted optical quadrature and SQP from w5_rotation.mjs, original SHA-256
// cf06dcc381816330e6a77d8d6818f0fc77f980b32b5be71a01fc392df7f9c354.
// E3/E4 is cemented at the aperture. Optionally make E5/E6 a second real
// contact. Two more optical coordinates disappear; mechanical radii remain
// shared and the second Snell interface is evaluated in the actual media.
function makeTools(joint=true,tight=true){
// around the outer distortion turning point. Full angular scan at replay.
function focusedS(a,ns,env,step){
   if(!(step>0))return;
   const add=deg=>system(a,ns,deg,1,env,true);
   if(step<1){for(let t=step;t<30;t+=step)if(t%10!==0)add(t);return}
   for(let t of [2,5,7.5,12.5,15,17.5,22.5,24,25,26,26.75,27.25,27.625,27.875])add(t);
   for(let t=28;t<30;t+=.125)add(t);
}
// Normalised physical coordinates for one real E3/E4 joint with aperture on the joint.
// Keep the catalogue fixed for every reported point.
const EFs=23.52001,Fs=3.800002;
function bendZ(x) {
 return [...x.slice(0,16).filter((q,i)=>i!==6&&i!==15&&(!joint||i!==10)).map(c=>100*c),
         ...x.slice(16,31).filter((q,i)=>i!==5&&(!joint||i!==9)),x[31]];
}
function physicalZ(z,ns,E=EFs,F=Fs){
 let a=new Float64Array(37);
 let pos=0;
 for(let k=0;k<15;k++)a[k]=(k===6?a[5]:joint&&k===10?a[9]:.01*z[pos++]);
 for(let k=0;k<15;k++)a[k+16]=((k===5||joint&&k===9)?0:z[pos++]);
 a[31]=z[pos++];
 let A=1,B=0,C=0,D=1,n=1;
 for(let k=0;k<=15;k++){
    if(k===5||joint&&k===9)continue;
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
 let radius=Math.max(R[4],R[7]);R.fill(radius,4,8);if(joint)R.fill(Math.max(R[8],R[10]),8,12);
 for(let j=0;j<16;j++)if(j!==6&&(!joint||j!==10)){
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
    ttl+=a[i+16];if(i==5||i==15||joint&&i==9)continue;
    let r=Math.min(R[i],R[i+1]);
    safe.push(a[i+16]-(i%2?.0003:2.00006),a[i+16]+sag(i+1,r)-sag(i,r)-(i%2?.0003:1.00006));
 }
 safe.push(a[31]-12.00006,79.99988-ttl);
 for(let v of dist)safe.push((.019998-v)*15.,(.019998+v)*15.);
 return {con:safe,slack:Math.min(...safe),R,dist,walk,peak};
}
// Standalone diagnostic for a single physical E3 / E4 contact.
// Store the geometrical lengths, NOT monochrome transmission weights, per ray.
// Pupil is specified on the actual marked surface in stop coordinates.
function system(a,ns,th,w,env,chiefOnly=false) {
 const c=[],t=[],n=[],plate=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<16;k++) {
   if(k===5||joint&&k===9){if(a[k]!==a[k+1]||a[k+16]!==0)throw Error('missing joint');continue}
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
       if(env)env.hits++;const f=c[q],aa=z-0.5*f*(x*x+y*y+z*z),bb=k-f*(i*x+j*y+k*z);
       const root=Math.sqrt(bb*bb+2*f*aa);
       let L=bb>0?-2*aa/(bb+root):(bb-root)/f;
       x+=L*i;y+=L*j;z+=L*k;op+=one*L;
       if(q>0 && plate[q-1]>=0)r[5+plate[q-1]]=L;
       if(q===5&&env?.virtualDepth){
          // Diagnostic only. Freeze directions, stop radius, wave phase
          // and all other propagation. Change the E3 chord in absorption.
          const v=env.virtualDepth,a0=x*x+y*y;
          const z0=v.t+v.c5*a0/(1+Math.sqrt(1-v.c5*v.c5*a0));
          const A=z0-.5*v.c4*(a0+z0*z0),B=k-v.c4*(x*i+y*j+z0*k);
          const d=2*A/(B+Math.sqrt(B*B+2*v.c4*A));
          const X=x-d*i,Y=y-d*j,Z=z0-d*k;
          const ca=-v.c4*(X*i+Y*j)+(1-v.c4*Z)*k;
          const eps=1-one*one*(1-ca*ca);
          if(d>0&&eps>0&&ca>0){
             r[7]=d;v.air=Math.min(v.air,Math.sqrt(eps));v.rho=Math.max(v.rho,Math.hypot(X,Y));
          }else throw Error('virtual E3 inaccessible '+[d,ca,eps]);
       }
       const nx=-f*x,ny=-f*y,nz=1-f*z,ca=nx*i+ny*j+nz*k,e=one/n[q],ct=Math.sqrt(1-e*e*(1-ca*ca)),g=ct-e*ca;
       const I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
       if(env)env.ct=Math.min(env.ct,ct);
       if(!(nz>0 && ca>0 && ct>0 && K>0 && (q===0 || (env?L>=-2.:L>=0))))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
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
          let id=q+(q>5)+(joint&&q>=8);if(q===5&&r.length>=39){r[31]=x;r[32]=y;r[33]=z;r[34]=i;r[35]=j;r[36]=k;r[37]=ca;r[38]=ct;}shot[id]=x*x+y*y;if(r.length>=31)r[15+id]=Math.sqrt(shot[id]);if(joint&&id===10)shot[9]=shot[10];
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     if(env){
       for(let f=0;f<16;f++)env.h[f]=Math.max(env.h[f],shot[f]);
       env.walk=Math.min(env.walk,walk);
     }
     const last=-z/k;if(env){env.completed++;env.walk=Math.min(env.walk,last)}
     if(r.length>14){r[13]=x0;r[14]=y0;}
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
function env0(){return {h:new Array(16).fill(0),dist:[],ct:1.,walk:100.,launched:0,aimed:0,hits:0,completed:0}}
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
 let sum=0,flux=1,mtf=[],r=[],dims=[],components=[];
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
      let re=0,im=0,en=0,phase=[],bs=[],uniform=0;
      for(let w=0;w<3;w++){
          let S=waves[w],L=20*S.wl*(N-1)/Math.abs(S.width[j]),lo=Math.floor(L),f=L-lo;
          let reg=-40*Math.PI*(S.chief[1-j]-waves[1].chief[1-j]);
          let u=new Float64Array(13),v=new Float64Array(13);
          dims.push(lo);
          for(let g=0;g<2;g++)for(let p of lattice(N,lo+g,j,n,m)){
             S.trace(p[0],p[1],u);S.trace(p[2],p[3],v);
             uniform+=p[4]*(g?f:1-f)/3;
             let h=p[4]*(g?f:1-f)*transmit(u,al,w)*transmit(v,al,w)/(3*lens[w]);
             let q=reg+(S.width[j]>0?-1:1)*(S.phase(u)-S.phase(v));
             re+=h*Math.cos(q);im+=h*Math.sin(q);en+=h;phase.push(q);bs.push(h);
          }
      }

      let M=Math.hypot(re,im),ang=Math.atan2(im,re),c=2*(2-en-M);
      if(!(c>0))throw Error('quadrature');
      mtf.push(M);sum+=(1-M)**2/8;
      components.push({theta,direction:j,M,uniform,en,raw:(1-uniform)**2/8,absorption:((1-en)**2-(1-uniform)**2)/8,phase:((1-M)**2-(1-en)**2)/8});
      r.push((1-en)/Math.sqrt(8));
      for(let k=0;k<phase.length;k++)r.push(Math.sqrt(c*bs[k]/8)*Math.sin(.5*(phase[k]-ang)));
   }
 }
 if(stats)stats.pupil+=12*(5+n*m*18);
 return {score:sum,flux,mtf,r,dims,components};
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

function correct(fn,z,steps=45,ls=1.e-5,limit=.92,age=1){
  let count=0,failed=0;
  function run(y){count++;let r=fn(y);if(!r)failed++;return r}
  let n=z.length,r=run(z),path=[],checks=0;
  if(!r)return null;
  let best=r.slack> -1.e-6?[z,r]:null;
  const raw=r;
  let J,A,stale=0,history=[];
  for(let i=0;i<steps;i++){
     let fresh=stale===0;
     if(fresh){
     J=[];A=r.con.map(()=>new Float64Array(n));history=[];
     for(let k=0;k<n;k++){
        let a=z.slice(),h=1.e-6;a[k]+=h;let q=run(a);
        if(!q){a[k]-=2*h;h=-h;q=run(a)}
        if(!q)return {z,r,raw,best,path,count,failed,checks};
        let u=Float64Array.from(q.r,(v,j)=>(v-r.r[j])/h);J.push(u);
        for(let j=0;j<q.con.length;j++)A[j][k]=(q.con[j]-r.con[j])/h;
     }
     checks++;
     }
     let H=J.map(u=>J.map(v=>dot(u,v))),c=J.map(u=>-dot(u,r.r));
     let accepted=false;const priorLambda=ls;
     for(let k=0;k<(fresh?6:2)&&!accepted;k++){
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
             if(age>1){
                let step=a.map((v,j)=>v-z[j]),D=dot(step,step);
                stale++;
                if(stale>=age||D<1.e-14||t<.12||!Number.isFinite(q.loss))stale=0;
                if(stale){
                   // A multisecant update on the orthogonal innovation.
                   // Reset when successive iterations are almost collinear.
                   let u=step.slice();
                   for(let p of history){let f=dot(p,u);for(let k=0;k<n;k++)u[k]-=p[k]*f}
                   if(dot(u,u)<.12*D){u=step.slice();history=[]}
                   let f=1./dot(u,step),h=1/Math.sqrt(dot(u,u));
                   history.push(u.map(x=>x*h));
                   let residual=q.r.map((v,k)=>v-r.r[k]);
                   let constraints=q.con.map((v,k)=>v-r.con[k]-dot(A[k],step));
                   for(let j=0;j<n;j++)for(let k=0;k<residual.length;k++)residual[k]-=J[j][k]*step[j];
                   for(let j=0;j<n;j++){
                      let w=u[j]*f;
                      for(let k=0;k<residual.length;k++)J[j][k]+=w*residual[k];
                      for(let k=0;k<constraints.length;k++)A[k][j]+=w*constraints[k];
                   }
                }
             }
             z=a;r=q;accepted=true;
             if(q.slack>=-1.e-7&&(!best||q.loss<best[1].loss))best=[z,q];
             break;
          }
          t*=.5;
       }
       if(!accepted)ls*=8.;
     }
     if(!accepted&&!fresh){stale=0;ls=priorLambda;continue}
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

function analytic(a,ns,al,H,N=256,n=6,m=8,stats=null,major=false){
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
       r.push((1-en)/Math.sqrt(8));
       if(major) {
          // Unwrapped global majorizer from 1-cos x <= x*x/2.
          // Preserve the full sine-free GN geometry at zero lag blend.
          let mean=j?0:dot(phase,amp)/en,V=0;
          for(let k=0;k<amp.length;k++)V+=amp[k]*(phase[k]-mean)**2;
          const d=(1-en+V*.25)/8;
          if(!(d>0))throw Error('unwrapped');
          for(let k=0;k<amp.length;k++)r.push(Math.sqrt(d*amp[k])*(phase[k]-mean));
          continue;
       }
       if(j&&re<=0)throw Error('negative sagittal');
       if(tight)compressed(phase,amp,blend,ang,c,r);else for(let k=0;k<phase.length;k++)r.push(Math.sqrt(c*amp[k]/8)*Math.sin(.5*(phase[k]-ang)));
    }
 }
 return {r,mtf,dims,score,flux};
}
return {lattice,gauss,dualstep,triangular,chol,bendZ,physicalZ,mechanics,system,env0,focusedS,moment,snap,analytic,correct,dot,transmit};
}

const carryglue=(v,t,m,n)=>{let a=[...v.physical],n0=v.n[4][1],m0=v.n[5][1];n=n||n0;m=m||m0;let u=a[24]/n0,z=a[26]/m0,g=a[25],p=(1-n0)*a[9],q=(m0-1)*a[10],tot=a[24]+a[25]+a[26],B=u+z+g-u*(g+z)*p-z*(g+u)*q+u*z*g*p*q,A=1-(g+z)*p-z*q+z*g*p*q-B*(n0-1)*a[8],D=1-u*p-(g+u)*q+u*g*p*q-B*(1-m0)*a[11];
u=t/n;z=(tot-t)/m;let K=(u+z-B)/(u*z);a[9]=a[10]=K/(m-n);a[8]=(1-z*K-A)/(B*(n-1));a[11]=(1-u*K-D)/(B*(1-m));a[24]=t;a[25]=0;a[26]=tot-t;
let r=7.16,rl=5.54678,s=(c,y)=>c*y*y/(1+Math.sqrt(1-c*c*y*y));return {a,A,B,D,n,m,t,edge45:a[23]+s(a[8],rl)-s(a[7],rl),edge5:t+s(a[9],r)-s(a[8],r),edge6:a[26]+s(a[11],r)-s(a[9],r)}
},heal4=(v,n4,m,g,t5,c8,c7=c8)=>{
let ref=((v,n4,n6,c8,g,t5,t6,d9=0,c9=undefined)=>{
let y=v.physical,nz=v.n.map(r=>r[1]),A=1,B=0,C=0,D=1,total=0,n5=nz[2],n,m;
for(let i=6;i<=11;i++){n=nz[i>>1];m=(n-1)*(1-2*(i%2))*y[i];C-=m*A;D-=m*B;if(i===11)break;let h=y[16+i]/(i%2?1:n);A+=h*C;B+=h*D;total+=y[16+i]}
let base={A,B,C,D,total};
let t4=total-g-t5-d9-t6,u=t4/n4,a=t5/n5,w=t6/n6,p0=y[6]*(n4-1);
A+=B*p0;C+=D*p0;B-=u*A;D-=u*C;
let q=c8*(n5-1),a0=1-a*q,b0=g+a-a*g*q,c0=-q,e0=1-g*q;
if(c9!==undefined){let p=c9*(1-n5);c0-=p*a0;e0-=p*b0;a0+=d9*c0;b0+=d9*e0}
let K=(b0+w*e0-B)/(w*b0),p=(a0+w*(c0-K*a0)-A)/B,f=(e0-K*b0-D)/B,c7=p/(1-n4),c10;
if(c9===undefined)c9=c10=K/(n6-n5);else c10=K/(n6-1);
let c11=f/(1-n6),sag=(c,r)=>c*r*r/(1+Math.sqrt(1-c*c*r*r)),r4=5.5467828,r5=d9>0?6.609686:7.173750,r6=7.17375;
return {base,n4,n6,c7,c8,c9,c10,c11,t4,t5,t6,g,d9,cap:Math.max(Math.abs(c7*r4),Math.abs(c8*r5),Math.abs(c9*r5),Math.abs(c10*r6),Math.abs(c11*r6)),edge4:t4+sag(c7,r4)-sag(y[6],r4),gap45:g+sag(c8,r4)-sag(c7,r4),edge5:t5+sag(c9,r5)-sag(c8,r5),gap56:d9+sag(c10,r5)-sag(c9,r5),edge6:t6+sag(c11,r6)-sag(c10,r6),K,post:{A,B,C,D}}
})(v,n4,m,0,g,t5,2.1),n=v.n[2][1],k=v.physical[6];let {A,B,C,D,total:T}=v.target||ref.base;A+=B*k*(n4-1);C+=D*k*(n4-1);
let u=t5/n,p=c7*(1-n4),q=c8*(n-1),P=p+q-g*p*q,z=1-g*p-u*P,b=g+u*(1-g*q);
let w=(z*(B-A*(T-g-t5)/n4)-b*A)/(1-z*m*A/n4),t6=m*w,t4=T-g-t5-t6,K=(z-A-w*P)/(w*z),c9=K/(m-n),f=(-P-K*z-C)/A,c11=f/(1-m);
let r=7.17,r4=5.54678,sg=(c,r)=>c*r*r/(1+Math.sqrt(1-c*c*r*r));
return {n4,m,t4,g,t5,t6,c7,c8,c9,c11,chi:c9-c8,edge4:t4+sg(c7,r4)-sg(k,r4),gap45:g+sg(c8,r4)-sg(c7,r4),edge5:t5+sg(c9,r)-sg(c8,r),edge6:t6+sg(c11,r)-sg(c9,r),petz:(1-1/n4)*(k-c7)+(1-1/n)*(c8-c9)+(1-1/m)*(c9-c11)}
},apply4=(v,h)=>{let a=[...v.physical];for(let [i,c] of [h.c7,h.c8,h.c9,h.c9,h.c11].entries())a[i+7]=c;for(let [i,c] of [h.t4,h.g,h.t5,0,h.t6].entries())a[i+22]=c;return {...v,physical:a,contacts:[3,5]}};

function gen(data,tag="inverse",opt={}){
 let {t=2.04,c=-.135,g=.0003}=opt;
 const S=data[opt.parent||'carry'];
 let v={physical:S.phys,ids:S.glass,n:S.ns},T=JSON.parse(JSON.stringify(S));
 T.joint=!['air','base'].includes(tag);
 T.tag=tag;
 if(tag==='inverse')T.phys=carryglue(v,t).a;
 if(tag==='direct')T.phys[25]=0;
 if(!['air','base','direct','inverse'].includes(tag)){
   for(let [i,name]of [[3,opt.g4||(['low','high'].includes(tag)?'MISC:Rubin-lowiron':'')],[5,opt.g6||(tag==='high'?'SUMITA:K-PSFn215':'')]]){
     if(name){T.glass[i]=name;[T.ns[i],T.al[i]]=data.catalogue[name]}
   }
   if(opt.grey5){T.glass[4]="MISC:Rubin-grey";[T.ns[4],T.al[4]]=data.catalogue[T.glass[4]]}
   let h=heal4(v,T.ns[3][1],T.ns[5][1],g,t,c,opt.c7);
   T.phys=apply4(v,h).physical;
 }
 return T;
}

function rms(T,a,ns,env,n,m,edge=0){
 let r=[];
 let q=T.gauss(n);
 if(edge) q=[...q.map(([u,p])=>[u,p*(1-edge)]),[1,edge]];

 for(let th of [0,10,20,30]){
    let rays=[],mean=0;
    for(let w=0;w<3;w++){
      let S=T.system(a,ns,th,w,env);
      for(let [u,p] of q)for(let j=0;j<m+Number(!!edge);j++){
         let phi=Math.PI*(j+(edge?0:.5))/m,rr=Math.sqrt(u);
         let z=S.ray(rr*Math.sin(phi),rr*Math.cos(phi));
         const wt=p/(3*m)*(edge&&(j===0||j===m)?.5:1);
         rays.push([z[0],z[1],Math.sqrt(wt*.25)]);mean+=wt*z[1];
      }
    }
    for(let [x,y,p] of rays)r.push(p*x,p*(y-mean));
 }
 let loss=T.dot(r,r);
 return {r,loss,um:1000*Math.sqrt(loss)};
}

function measure(T,S,ledger,opts){
 let {mode,n=2,m=5,g=1,soft=0,grid=256,beta=.8,nn=n,mm=m}=opts;
 let H=['major','otf'].includes(mode)?T.moment(n,m,beta):null;
 return z=>{
    let env=T.env0();
    ledger.calls++;
    try{
       let a=T.physicalZ(z,S.ns),p;
       if(mode==='rms')p=rms(T,a,S.ns,env,n,m,opts.edge);
       else{
         p=(mode==='snap'?T.snap(a,S.ns,S.al,grid,n,m,env)
            :T.analytic(a,S.ns,S.al,H,grid,nn,mm,env,mode==='major'));
         p.loss=T.dot(p.r,p.r);p.um=p.score;
       }
       T.focusedS(a,S.ns,env,g);
       const b=T.mechanics(a,env);
       b.ct=env.ct;
       if(opts.ct){b.con.push(env.ct-opts.ct);b.slack=Math.min(b.slack,env.ct-opts.ct)}
       if(soft) {
         // Positive soft residuals for active ray-clearance constraints.
         for(let h of b.con)p.r.push(soft*Math.min(h,0));
         p.loss=T.dot(p.r,p.r);
       }
       return {...p,...b};
    }catch(e){ledger.failed++;ledger.err=String(e);return null}
    finally {for(let k of ['launched','completed','hits','aimed']) ledger[k]+=env[k]}
 };
}
function book(){return {calls:0,failed:0,launched:0,completed:0,hits:0,aimed:0}}
function brief(p){
 if(!p)return null;
 let {score,um,loss,slack,flux,walk,peak,dist,R,con}=p;
 return {score,um,loss,slack,flux,walk,peak,ct:p.ct,dist:[Math.min(...dist),Math.max(...dist)],tight:con.map((x,i)=>[i,x]).filter(([i,x])=>x<1e-5),radii:R.filter((q,i)=>i%2===0)};
}
function probe(S,n=5,m=6,spread=1,grid=256){
 const T=makeTools(!!S.joint);
 let ledger=book(),z=T.bendZ(S.phys),res={ledger};
 for(let mode of ['rms','snap']){
    const p=measure(T,S,ledger,{mode,n,m,g:spread,grid})(z);
    res[mode]=brief(p);
    if(mode==='snap'&&p)res.mtf=p.mtf;
 }
 return res;
}
function run(S,stage,keep=false){
 const T=makeTools(!!S.joint),ledger=book(),z=T.bendZ(S.phys);
 let fn=measure(T,S,ledger,stage);
 let out=T.correct(fn,z,stage.steps,stage.ls??1e-7,stage.limit??.55,stage.age??1);
 if(!out)return {stage,ledger,S,ok:false};
 let [y,p]=keep&&out.best?out.best:[out.z,out.r];
 return {stage,ledger,S:{...S,phys:Array.from(T.physicalZ(y,S.ns))},ok:true,
         raw:brief(out.raw),result:brief(p),last:brief(out.r),best:brief(out.best?.[1]),
         checks:out.checks,path:out.path};
}

function rearrange(data,catalogue,parent='KWp3',N=55000,seed=137,steps=240,match=false){
 let t0=Date.now();
 const S=data[parent],a=S.phys,v={physical:a,n:S.ns},T=makeTools(true);
 let count={samples:0,thickness:0,shape:0,chosen:0,quadrature:0,physical:0},ledger=book();
 let items=Object.keys(catalogue);
 let select=(lo,hi)=>items.filter(k=>catalogue[k][0][1]>=lo&&catalogue[k][0][1]<=hi);
 let L=select(1.44,1.57),M=select(1.735,2.2),H=select(1.94,2.2);
 let rng=seed,rand=()=>{rng=(1664525*rng+1013904223)>>>0;return rng/4294967296};
 const pick=L=>L[Math.floor(rand()*L.length)];
 let R4=parent==='KWp3'?5.669:5.548,R5=parent==='KWp3'?7.63:7.174;
 function petz(a,ns,w){
   let p=0;
   for(let k=3;k<=5;k++)p+=(1-1/ns[k][w])*(a[2*k]-a[2*k+1]);
   return p;
 }
 const P0=petz(a,S.ns,1);
 function matrix(a,ns,w){
   let A=1,B=0,C=0,D=1;
   for(let k=6;k<=11;k++){
      let n=ns[k>>1][w],p=(k%2?1-n:n-1)*a[k];
      C-=A*p;D-=B*p;
      if(k<11){let u=a[16+k]/(k%2?1:n);A+=C*u;B+=D*u}
   }
   return [A,B,C,D];
 }
 const P=[0,1,2].map(w=>matrix(a,S.ns,w));
 function sag(c,r){return c*r*r/(1+Math.sqrt(1-(c*r)**2))}
 let candidates=[],pre=[];
 for(let i=0;i<N;i++){
    count.samples++;
    let g4=rand()<.14?S.glass[3]:pick(L),g6=rand()<.55?pick(H):pick(M);
    let n4=catalogue[g4][0][1],n6=catalogue[g6][0][1];
    let t=2.0002+4.3*rand()**2,g=.0003+4.5*rand()**2;
    let c=-.995/R5+.073*rand()**1.7;
    let c7=c+(-.025+(.025+.044*g)*rand());
    if(Math.abs(c7)*R4>.999)continue;
    let roots=match==='exact'?capHeal(v,P0,n4,n6,g,t,c,.999/R4):[c7];
    if(match==='exact')count.roots=(count.roots||0)+roots.length;
    for(let c7 of roots){
    let h=heal4(v,n4,n6,g,t,c,c7);
    if(match===true){
       for(let q=0;q<4;q++){
          let d=heal4(v,n4,n6,g,t,c,c7+1e-6);
          c7-=Math.max(-.025,Math.min(.025,(h.petz-P0)*1e-6/(d.petz-h.petz)));
          h=heal4(v,n4,n6,g,t,c,c7);
       }
    }
    if(match==='exact'&&!(Math.abs(h.petz-P0)<1e-10)) {count.spurious=(count.spurious||0)+1;continue}
    if(!(h.t4>=2&&h.t6>=2))continue;
    count.thickness++;
    if(!(Math.max(Math.abs(c7)*R4,Math.abs(h.c9)*R5,Math.abs(h.c11)*R5)<.999))continue;
    let e=[
      h.t4+sag(c7,R4)-sag(a[6],R4)-1,
      g+sag(c,R4)-sag(c7,R4),
      t+sag(h.c9,R5)-sag(c,R5)-1,
      h.t6+sag(h.c11,R5)-sag(h.c9,R5)-1
    ];
    if(Math.min(...e)<-.015)continue;
    count.shape++;
    let b=apply4(v,h).physical;
    let ns=S.ns.slice();ns[3]=catalogue[g4][0];ns[4]=catalogue['MISC:Rubin-grey'][0];ns[5]=catalogue[g6][0];
    let spec=0;
    for(let w of [0,2]){
       let y=matrix(b,ns,w).map((x,j)=>x-P[w][j]),[A,B,C,D]=y;
       spec+=(A*4+C*76)**2+(B*.4+D*7.6)**2;
    }
    let shape=((c7-a[7])/.018)**2+((c-a[8])/.025)**2+((h.c11-a[11])/.018)**2+
              ((n4-S.ns[3][1])/.035)**2+((h.t4-a[22])/2)**2;
    let score=spec+((h.petz-P0)*30)**2+shape*.001;
    pre.push({score,g4,g6,c,c7,g,t,petz:h.petz-P0,spec,shape});
    }
 }
 pre.sort((a,b)=>a.score-b.score);
 let temp={...data,catalogue};
 for(let b of pre.slice(0,steps)){
    count.chosen++;
    let U=gen(temp,'regen',{...b,parent,grey5:true});
    let z=T.bendZ(U.phys);
    let p=measure(T,U,ledger,{mode:'rms',n:2,m:4,g:0,edge:.04})(z);
    if(!p)continue;
    count.quadrature++;
    let violation=Math.sqrt(p.con.reduce((s,v)=>s+Math.min(0,v)**2,0));
    if(violation<.03)count.physical++;
    let val=Math.sqrt(p.loss+(violation*.10)**2);
    candidates.push({b,val,slack:p.slack,um:p.um,ct:p.ct,walk:p.walk,violation});
 }
 candidates.sort((a,b)=>a.val-b.val);
 let top=candidates.slice(0,20);
 return {settings:{parent,N,seed,steps,match},count,ledger,top,elapsedMs:Date.now()-t0};
}

// Fixed d-line E4--6 transfer and total length. Given E4/E6 catalogue
// materials, E5 thickness and entrance, and gap, the E4 exit coordinate
// x is the last degree of freedom for restoring the Petzval sum.
// Multiply by A*z*n*m*U instead of subtracting singular rational terms.
function cubicRoots(f,lo,hi){
 const h=(hi-lo)/2,c=(hi+lo)/2;
 let y0=f(c),y1=f(c+h),ym=f(c-h),yt=f(c+h*.5);
 let d=y0,b=(y1+ym)*.5-d,q=(y1-ym)*.5;
 let a=(q*.5+b*.25+d-yt)*8/3;
 let t=q-a;
 const g=u=>((a*u+b)*u+t)*u+d;
 let split=[-1,1];
 let det=b*b-3*a*t;
 if(det>=0){
   let w=-b-(b>=0?1:-1)*Math.sqrt(det);
   for(let x of [w/(3*a),t/w])if(x>-1&&x<1)split.push(x);
 }
 split.sort((x,y)=>x-y);
 let roots=[];
 for(let i=1;i<split.length;i++){
    let l=split[i-1],u=split[i],L=g(l),U=g(u);
    if(L===0)roots.push(c+h*l);
    if(L*U>=0)continue;
    for(let m=0;m<53;m++){
       let r=(l+u)*.5,v=g(r);
       if(L*v<=0)u=r;else l=r;
    }
    roots.push(c+h*(l+u)*.5);
 }
 if(g(1)===0)roots.push(c+h);
 return roots;
}
function capHeal(v,P0,alpha,m,g,t5,c8,limit=.174){
 const a=v.physical,n=v.n[2][1],k=a[6];
 let A=1,B=0,C=0,D=1,T=0;
 for(let i=6;i<=11;i++){
    let r=v.n[i>>1][1],u=(r-1)*(1-2*(i%2))*a[i];
    C-=u*A;D-=u*B;
    if(i<11){let e=a[16+i]/(i%2?1:r);A+=C*e;B+=D*e;T+=a[16+i]}
 }
 if(v.target)({A,B,C,D,total:T}=v.target);
 let entry=k*(alpha-1);A+=B*entry;C+=D*entry;
 let q=(n-1)*c8,u=t5/n,b=g+u*(1-g*q),F=B-A*(T-g-t5)/alpha;
 const polynomial=x=>{
    let p=(1-alpha)*x,P=p+q-g*p*q,z=1-g*p-u*P,U=z*F-b*A,V=1-z*m*A/alpha;
    return ((entry+p)/alpha+q/n-P0)*A*U*z*n*m+A*((z-A)*V-U*P)+n*z*((A-z)*V-U*C);
 };
 return cubicRoots(polynomial,-limit,limit);
}

function block47(a,ns,w=1){
 let A=1,B=0,C=0,D=1,total=0,petz=0;
 for(let k=6;k<=13;k++){
    let n=ns[k>>1][w],p=a[k]*(n-1)*(k%2?-1:1);
    C-=p*A;D-=p*B;petz+=p/n;
    if(k!==13){
       let t=a[16+k]/(k%2?1:n);
       A+=C*t;B+=D*t;total+=a[16+k];
    }
 }
 return {A,B,C,D,total,petz};
}
function retarget47(B0,n7,cp,cq,t7,g7){
 let {A,B,C,D,total,petz}=B0;
 let p=(n7-1)*cp,q=(1-n7)*cq;
 C+=A*q;D+=B*q;
 A-=t7*C/n7;B-=t7*D/n7;
 C+=A*p;D+=B*p;
 A-=g7*C;B-=g7*D;
 return {A,B,C,D,total:total-t7-g7,petz:petz-(p+q)/n7};
}
function build47(data,catalogue,parent,b){
 let {g4,g6,g7,c,c7,t,g,cp,cq,t7,gap}=b;
 let S=data[parent],T=JSON.parse(JSON.stringify(S)),v={physical:S.phys,n:S.ns};
 for(let [i,key]of [[3,g4],[4,'MISC:Rubin-grey'],[5,g6],[6,g7]]){
    T.glass[i]=key;[T.ns[i],T.al[i]]=catalogue[key];
 }
 v.target=retarget47(block47(S.phys,S.ns),T.ns[6][1],cp,cq,t7,gap);
 let h=heal4(v,T.ns[3][1],T.ns[5][1],g,t,c,c7);
 let a=apply4(v,h).physical;
 a[12]=cp;a[13]=cq;a[27]=gap;a[28]=t7;
 T.phys=a;T.joint=true;T.tag='kw47';return T;
}
function search47(data,catalogue,parent='KWp3',N=40000,seed=314,steps=240,opt={}){
 let t0=Date.now(),S=data[parent],a=S.phys,v={physical:a,n:S.ns},Z=makeTools(true);
 let P=[0,1,2].map(w=>block47(a,S.ns,w));
 let rng=seed,rand=()=>{rng=(1664525*rng+1013904223)>>>0;return rng/4294967296};
 let pick=x=>x[Math.floor(x.length*rand())];
 let select=(lo,hi)=>Object.keys(catalogue).filter(k=>catalogue[k][0][1]>=lo&&catalogue[k][0][1]<=hi);
 let L=select(1.44,1.6),M=select(1.76,2.2),H=select(1.94,2.2),R=select(1.63,2.2);
 let R4=parent==='KWp3'?5.67:5.55,R5=(opt.scale??1)*(parent==='KWp3'?7.63:7.18);
 let R7=(opt.scale??1)*(parent==='KWp3'?8.66:8.15);
 let sag=(c,r)=>c*r*r/(1+Math.sqrt(1-(c*r)**2));
 let count={samples:0,edge7:0,roots:0,closed:0,thickness:0,caps:0,edges:0,chosen:0,physical:0,small:0},ledger=book();
 let pre=[],top=[];
 for(let i=0;i<N;i++){
    count.samples++;
    let g4=rand()<.14?S.glass[3]:pick(L),g6=rand()<.55?pick(H):pick(M),g7=rand()<.15?S.glass[6]:pick(R);
    let n4=catalogue[g4][0][1],n6=catalogue[g6][0][1],n7=catalogue[g7][0][1];
    let t=2.0002+3.1*rand()**2,g=.0003+2.4*rand()**2;
    let c=-.995/R5+.069*rand()**1.7;
    let t7=2.0002+4.7*rand()**1.7,gap=.05+6.8*rand();
    let target=P[1].petz;
    let p7=(a[12]-a[13])*(1-1/S.ns[6][1]);
    let y=(p7+(rand()-.32)*.018)/(1-1/n7);
    let cp=a[12]+(rand()-.68)*.085,cq=cp-y;
    if(!(Math.max(Math.abs(cp),Math.abs(cq))*R7<.998))continue;
    if(!(t7+sag(cq,R7)-sag(cp,R7)>.91&&a[29]+sag(a[14],R7)-sag(cq,R7)>-.10))continue;
    count.edge7++;
    v.target=retarget47(P[1],n7,cp,cq,t7,gap);
    let P0=v.target.petz+(opt.shift??0);
    let roots=capHeal(v,P0,n4,n6,g,t,c,.999/R4);count.roots+=roots.length;
    for(let c7 of roots){
       let h=heal4(v,n4,n6,g,t,c,c7);
       if(!(Math.abs(h.petz-P0)<1e-10))continue;
       count.closed++;
       if(!(h.t4>1.95&&h.t6>1.95))continue;
       count.thickness++;
       if(!(Math.max(Math.abs(h.c9),Math.abs(h.c11))*R5<.999))continue;
       count.caps++;
       let e=[
         h.t4+sag(c7,R4)-sag(a[6],R4)-1,
         g+sag(c,R4)-sag(c7,R4),
         t+sag(h.c9,R5)-sag(c,R5)-1,
         h.t6+sag(h.c11,R5)-sag(h.c9,R5)-1,
         gap+sag(cp,R5)-sag(h.c11,R5)
       ];
       if(Math.min(...e)<-.08)continue;
       count.edges++;
       let b={g4,g6,g7,c,c7,t,g,cp,cq,t7,gap};
       let U=build47(data,catalogue,parent,b),spec=0;
       for(let w of [0,2]){
          let y=block47(U.phys,U.ns,w),z=P[w];
          spec+=((y.A-z.A)*4+(y.C-z.C)*60)**2+((y.B-z.B)*.4+(y.D-z.D)*6)**2;
       }
       let d=block47(U.phys,U.ns,1);
       let closure=Math.max(...['A','B','C','D','total'].map(k=>Math.abs(P[1][k]-d[k])));
       let shape=((c7-a[7])/.018)**2+((c-a[8])/.025)**2+((h.c11-a[11])/.018)**2+
              ((n4-S.ns[3][1])/.035)**2+((h.t4-a[22])/2)**2+((cp-a[12])/.028)**2;
       let score=spec+shape*.0009;
       pre.push({b,spec,score,shape,closure,dp:d.petz-target});
    }
 }
 pre.sort((a,b)=>a.score-b.score);
 for(let row of pre.slice(0,steps)){
    count.chosen++;
    let U=build47(data,catalogue,parent,row.b);
    let p=measure(Z,U,ledger,{mode:'rms',n:2,m:4,g:0,edge:.04})(Z.bendZ(U.phys));
    if(!p)continue;
    count.physical++;
    let violation=Math.sqrt(p.con.reduce((x,u)=>x+Math.min(0,u)**2,0));
    if(violation<.03)count.small++;
    top.push({...row,um:p.um,violation,slack:p.slack,walk:p.walk,ct:p.ct,val:Math.sqrt(p.loss+(.08*violation)**2)});
 }
 top.sort((a,b)=>a.val-b.val);
 return {settings:{parent,N,seed,steps,opt},count,ledger,top:top.slice(0,20),elapsedMs:Date.now()-t0};
}

function matrix3(a,ns,w=1){
 let A=1,B=0,C=0,D=1,total=0,petz=0,n=1;
 for(let k=0;k<=5;k++){
   let m=k===5?ns[3][w]:k%2?1:ns[k>>1][w],p=(m-n)*a[k];
   C-=p*A;D-=p*B;petz+=p/(m*n);
   if(k<5){let u=a[16+k]/m;A+=u*C;B+=u*D;total+=a[16+k]}
   n=m;
 }
 return {A,B,C,D,total,petz};
}
function front3(S,U,c5,c4,t2,g23,opt={}){
 const a=S.phys,ns=U.ns;
 let {A,B,C,D,total,petz}=opt.base||matrix3(a,S.ns);
 const [n,m,r,s]=ns.slice(0,4).map(t=>t[1]);
 const t1=opt.t1??a[16],t3=opt.t3??a[20],g=total-t1-t2-t3-g23;
 if(!(g>0&&g23>0&&t2>0))return [];
 const u=t1/n,v=t2/m,p5=(s-r)*c5,p4=(r-1)*c4;
 C+=A*p5;D+=B*p5;
 A-=C*t3/r;B-=D*t3/r;
 C+=A*p4;D+=B*p4;
 A-=C*g23;B-=D*g23;
 let p12=petz-p5/(s*r)-p4/r+(opt.shift||0.);
 const d0=v*(g+u),d1=-v*g*u,q0=u+v+g-B,q1=-u*(g+v);
 const U0=(1-A)/(B*n)+(1-D)/(B*m)-p12;
 const P=(1-(g+v)/B)/n-u/(B*m),Q=(1-(g+u)/B)/m-v/(B*n),H=(g*v/n+u*g/m)/B;
 const c0=U0*d0+Q*q0,c1=U0*d1+P*d0+Q*q1+H*q0,c2=P*d1+H*q1;
 let disc=c1*c1-4*c2*c0;
 let powers;
 if(opt.direct) powers=[opt.direct*(1-n)];
 else if(disc<0)return [];
 else{
    let t=-.5*(c1+(c1>=0?1:-1)*Math.sqrt(disc));
    powers=[t/c2,c0/t];
 }
 const rows=[];
 for(let p of powers){
    let q=(q0+q1*p)/(d0+d1*p),A0=1-(g+v)*p-v*q+g*v*p*q;
    let D0=1-u*p-(g+u)*q+u*g*p*q;
    let x=a.slice();x[0]=(A0-A)/(B*(n-1));x[1]=p/(1-n);
    x[2]=q/(m-1);x[3]=(D0-D)/(B*(1-m));x[4]=c4;x[5]=x[6]=c5;
    x[16]=t1;x[17]=g;x[18]=t2;x[19]=g23;x[20]=t3;
    rows.push({...U,phys:x,joint:false});
 }
 return rows;
}
function frontScan(data,C,parent='KWp3',N=50000,seed=905,steps=260,opt={}){
 const t0=Date.now(),S=data[parent],a=S.phys,T=makeTools(false),ledger=book();
 let rng=seed,rand=()=>{rng=(1664525*rng+1013904223)>>>0;return rng/4294967296};
 let K=Object.keys(C).filter(k=>C[k][0][1]>1.54&&C[k][0][1]<1.96);
 const P=[0,1,2].map(w=>matrix3(a,S.ns,w));
 const sag=(c,r)=>c*r*r/(1+Math.sqrt(1-(c*r)**2));
 let count={generated:0,analytic:0,shape:0,sampled:0,traced:0,small:0},pre=[];
 let r1=15.2,r2=7.76,r3=5.67;
 for(let i=0;i<N;i++){
    count.generated++;
    let g2=rand()<.1?S.glass[1]:K[Math.floor(rand()*K.length)];
    if(opt.replace&&Math.abs(C[g2][0][1]-S.ns[1][1])<.002)continue;
    let ns=S.ns.slice(),al=S.al.slice(),glass=S.glass.slice();
    [ns[1],al[1]]=C[g2];glass[1]=g2;
    let U={...S,ns,al,glass};
    let d=rand()**1.5;
    let c5=a[5]+(opt.delta||.012)*rand();
    let c4=a[4]+(.05*rand()-.008)*d;
    let t2=Math.max(2.00006,a[18]+(5*rand()-2.3)*d);
    let g23=Math.max(.0003,a[19]+(7*rand()-3.)*d);
    let shift=(opt.shift??0)*(rand()-.5);
    let direct=opt.direct?a[1]+(rand()-.5)*.008:0;
    let proposals=front3(S,U,c5,c4,t2,g23,{shift,direct,base:P[1]});
    count.analytic+=proposals.length;
    for(let Q of proposals){
       let y=Q.phys;
       if(!(Math.max(Math.abs(y[0])*r1,Math.abs(y[1])*r1,Math.abs(y[2])*r2,Math.abs(y[3])*r2)<1.01))continue;
       let h=[y[16]-1+sag(y[1],r1)-sag(y[0],r1),y[17]+sag(y[2],r2)-sag(y[1],r2),
              y[18]-1+sag(y[3],r2)-sag(y[2],r2),y[19]+sag(y[4],r3)-sag(y[3],r3)];
       if(!(Math.min(...h)>-.65))continue;
       count.shape++;
       let mat=matrix3(y,ns),closure=Math.max(...['A','B','C','D','total'].map(k=>Math.abs(P[1][k]-mat[k])));
       let spec=0;
       for(let w of [0,2]){
          let b=matrix3(y,ns,w),p=P[w];
          let dA=b.A-p.A,dB=b.B-p.B,dC=b.C-p.C,dD=b.D-p.D;
          let u=4.25/P[1].A,h=-(P[1].B*.577)/P[1].A;
          let R0=dC-P[1].C*dA/P[1].A,R1=dD-P[1].C*dB/P[1].A;
          spec+=((R0*u)*32)**2+((R0*h+R1*.577)*32)**2;
       }
       let err=0;
       for(let k=0;k<5;k++)err+=((a[k]-y[k])*1.2)**2;
       let b=mat.petz-P[1].petz;
       let score=spec+err+(b*20)**2+.005*Math.min(0,h[2])**2;
       pre.push({S:Q,score,dp:b,closure,spec,err});
    }
 }
 pre.sort((a,b)=>a.score-b.score);
 let top=[];
 for(let row of pre.slice(0,steps)){
    let U=row.S;
    count.sampled++;
    let p=measure(T,U,ledger,{mode:'rms',n:2,m:4,g:0,edge:.015})(T.bendZ(U.phys));
    if(!p)continue;
    count.traced++;
    let v=Math.sqrt(p.con.reduce((x,u)=>x+Math.min(0,u)**2,0));
    if(v<.03)count.small++;
    let val=Math.sqrt(p.loss+.01*v*v);
    top.push({...row,um:p.um,slack:p.slack,violation:v,ct:p.ct,walk:p.walk,r3:p.R[4],val});
 }
 top.sort((a,b)=>a.val-b.val);
 return {settings:{parent,N,seed,steps,opt},count,ledger,top:top.slice(0,16),elapsedMs:Date.now()-t0};
}

// Exact input-domain diagnostics for angular bandwidth. Input launch is
// at the first vertex plane. P denotes unit direction in the image air.
function rayWidth(S,deg,w,step=.0001){
 let T=makeTools(!!S.joint),a=T.physicalZ(T.bendZ(S.phys),S.ns),env=T.env0();
 function field(t){
    let Q=T.system(a,S.ns,t,w,env);
    let line=(x,y)=>Q.trace(x,y,new Float64Array(15));
    let rays=[line(0,1),line(0,-1),line(1,0),line(-1,0)],yc=Q.chief[1];
    let B=rays.map(r=>r[4]-r[0]*r[2]-(r[1]-yc)*r[3]);
    return {rays,B,yc,Q};
 }
 let b=field(deg),g=field(deg+step),h=field(deg-step),t=deg*Math.PI/180;
 const k=180/(2*step*Math.PI),r=b.rays,d=(j,i=0)=>r[i][j]-r[i+1][j];
 const Yp=(g.yc-h.yc)*k;
 const dB=(g.B[0]-g.B[1]-h.B[0]+h.B[1])*k;
 const edge=i=>k*(r[i][0]*(g.rays[i][2]-h.rays[i][2])+(r[i][1]-b.yc)*(g.rays[i][3]-h.rays[i][3]));
 const defect=dB+edge(0)-edge(1),input=Math.cos(t)*d(14),measured=-d(3),chief=b.yc;
 const trans=Math.sin(t)*d(13,2),torque=(i)=>r[i][0]*r[i][3]-(r[i][1]-b.yc)*r[i][2];
 const tor=torque(2)-torque(3);
 const W=-d(2,2),F=b.Q.ef,dist=deg?b.yc/(F*Math.tan(t))-1:0;
 return {deg,w,chief,dist,F,Yp,distSlope:deg?(Yp-F*(1+dist)/Math.cos(t)**2)/(F*Math.tan(t)):0,
     tangential:{diam:d(14),input,defect,dB,edge:edge(0)-edge(1),width:measured,ideal:input/Yp,delta:-defect/Yp,error:measured-(input-defect)/Yp},
     sagittal:{diam:d(13,2),input:trans,defect:tor,width:W,ideal:deg?trans/chief:input/Yp,delta:deg?-tor/chief:-defect/Yp,error:deg?W-(trans-tor)/chief:W-(input-defect)/Yp},
     ledger:Object.fromEntries(['launched','completed','hits','aimed'].map(k=>[k,env[k]]))};
}
function rayReport(S,step=.0001){
 let table=[];
 for(let th of [0,10,20,30])for(let w of [0,1,2])table.push(rayWidth(S,th,w,step));
 return table;
}

// Reduced action sampled over the TRUE stop. The d-line chief provides one
// common image translation, and each colour loses only a constant phase.
// ray[4]=L, ray[2:4]=outgoing direction in air, ray[0:2]=sensor coordinate.
// A=L-P.(X-Yd) is stationary against a refraction-point perturbation in
// L-P.dX, without dropping pupil-angle terms or chief registration.
function action(T,S,opts,stats,target=null){
 let {n=3,m=6,edge=.13,spread=1}=opts;
 let area=[];
 for(let [u,p]of [...T.gauss(n).map(([v,t])=>[v,t*(1-edge)]),[1,edge]]){
   for(let i=0;i<=m;i++){
      const ang=Math.PI*i/m,t=Math.sqrt(u);
      area.push([t*Math.sin(ang),t*Math.cos(ang),Math.sqrt(p*(i===0||i===m?.5:1)/(12*m))]);
   }
 }
 return z=>{
   let a=T.physicalZ(z,S.ns),env=T.env0(),r=[],field=[];
   stats.calls++;
   try{
     for(let deg of [0,10,20,30]){
        const Q=[0,1,2].map(w=>T.system(a,S.ns,deg,w,env));
        let d=Q[1].chief[1];field.push(d);
        for(let w=0;w<3;w++){
           let q=Q[w],c=q.chief,v=new Float64Array(15);
           for(let [x,y,t]of area){
              q.trace(x,y,v);
              let e=(v[4]-c[4])-v[0]*v[2]-v[3]*(v[1]-d)+c[3]*(c[1]-d);
              r.push(t*1e3*e);
           }
        }
     }
     T.focusedS(a,S.ns,env,spread);
     if(target)for(let i=0;i<r.length;i++)r[i]-=target[i];
     let loss=T.dot(r,r),um=Math.sqrt(loss);
     return {...T.mechanics(a,env),r,loss,um,field,ct:env.ct};
   }catch(e){stats.failed++;stats.err=String(e);return null}
   finally{for(let k of ['launched','completed','hits','aimed'])stats[k]+=env[k]}
 };
}
function actionMap(S,opts={}){
 let t0=Date.now(),T=makeTools(false),ledger=book(),z=T.bendZ(S.phys),n=z.length;
 let f=action(T,S,opts,ledger),p=f(z),m=p.r.length,q=p.con.length;
 let indices=opts.indices||[1,3,4,5,6],v=indices.length*3,dim=n+v;
 let J=[],A=p.con.map(()=>new Float64Array(dim));
 const active=opts.active||p.con.map((a,i)=>[a,i]).filter(([a,i])=>a<1e-6).map(x=>x[1]);
 for(let j=0;j<dim;j++){
   let h=j<n?1.e-5:1.e-6,R=[];
   for(let d of [h,-h]){
      if(j<n){let x=z.slice();x[j]+=d;R.push(f(x))}
      else{
         let ns=S.ns.map(u=>u.slice());ns[indices[Math.floor((j-n)/3)]][(j-n)%3]+=d;
         R.push(action(T,{...S,ns},opts,ledger)(z));
      }
   }
   if(!R[0]||!R[1])throw Error('derivative '+j+' '+ledger.err);
   J.push(Float64Array.from(R[0].r,(x,k)=>(x-R[1].r[k])/(2*h)));
   for(let i=0;i<q;i++)A[i][j]=(R[0].con[i]-R[1].con[i])/(2*h);
 }
 let rho=opts.ridge??1.e-6,mu=opts.nr??1.e-4;
 let H=J.slice(0,n).map((a,i)=>J.slice(0,n).map((b,j)=>T.dot(a,b)+(i===j?rho:0)));
 let L=T.chol(H);
 if(!L)throw Error('geometry rank');
 let U=active.map(i=>T.triangular(L,A[i].slice(0,n)));
 let scale=U.map(b=>Math.max(1e-12,Math.sqrt(T.dot(b,b))));
 U=U.map((b,i)=>b.map(x=>x/scale[i]));
 let Z=T.chol(U.map((a,i)=>U.map((b,j)=>T.dot(a,b)+(i===j?1.e-11:0))));
 if(!Z)throw Error('constraints rank');
 let dz=[],V=[],sensitivity=[];
 for(let j=0;j<v;j++){
    let B=J[n+j],c=J.slice(0,n).map(a=>-T.dot(a,B)),x=T.triangular(L,c);
    let y=active.map((k,i)=>-A[k][n+j]/scale[i]-T.dot(U[i],x));
    let u=T.triangular(Z,T.triangular(Z,y),true);
    for(let i=0;i<active.length;i++)for(let k=0;k<n;k++)x[k]+=U[i][k]*u[i];
    let g=T.triangular(L,x,true),r=Array.from(B);
    for(let i=0;i<m;i++)for(let k=0;k<n;k++)r[i]+=J[k][i]*g[k];
    let margin=A.map(a=>a[n+j]+T.dot(g,a));sensitivity.push(margin);
    for(let i=0;i<n;i++)r.push(g[i]*Math.sqrt(rho));
    dz.push(Array.from(g));V.push(r);
 }
 const beta=opts.beta??1;
 let w0=Array.from(p.r,u=>u*(1-beta)),g0=Array(n).fill(0),margin0=p.con.map(()=>0);
 if(beta!==1){
    let x=T.triangular(L,J.slice(0,n).map(a=>-T.dot(a,w0)));
    let y=U.map(b=>-T.dot(b,x));
    let u=T.triangular(Z,T.triangular(Z,y),true);
    for(let i=0;i<active.length;i++)for(let k=0;k<n;k++)x[k]+=U[i][k]*u[i];
    g0=Array.from(T.triangular(L,x,true));
    for(let i=0;i<m;i++)for(let k=0;k<n;k++)w0[i]+=J[k][i]*g0[k];
    for(let k=0;k<n;k++)w0.push(g0[k]*Math.sqrt(rho));
    margin0=A.map(a=>T.dot(g0,a));
 }else w0.push(...g0);
 let G=V.map((a,i)=>V.map((b,j)=>T.dot(a,b)+(i===j?mu:0)));
 let R=T.chol(G.map(a=>a.slice()));
 if(!R)throw Error('material rank');
 for(let i=0;i<v;i++)for(let j=i+1;j<v;j++)R[i][j]=0;
 const bias=Array.from(T.triangular(R,V.map(a=>T.dot(a,w0))));
 const floor=T.dot(w0,w0)-T.dot(bias,bias);
 return {opts,indices,z,p,active,ledger,dz,sensitivity,G,R,g0,bias,floor,margin0,elapsedMs:Date.now()-t0};
}

// Meet in the middle in the profiled action metric. All suffix queries use
// the same Euclidean feature space. Exact box pruning only within selected
// catalogue subsets, with deterministic ties and optional visit limit.
function pairAction(S,C,M,opts={}){
 const date=Date.now(),K=M.indices,v=3*K.length,T=makeTools(false),R=M.R;
 const sizes=opts.sizes||[90,75,26,60,8],keep=opts.keep??24;
 const limits=opts.width||[[.20,14,.009],[.035,10,.013],[.12,5,.005],[.17,10,.008],[.12,4,.006]];
 const gc=([f,d,c])=>[d,(d-1)/(f-c),(f-d)/(f-c)];
 let lists=K.map((k,i)=>{
    let x=gc(S.ns[k]),L=limits[i],rank=[];
    for(let [id,[n,a]]of Object.entries(C)){
       if(Math.max(...a)>.08)continue;
       if(opts.allowed?.[k]&&!opts.allowed[k].includes(id))continue;
       let d=n.map((y,p)=>y-S.ns[k][p]),h=gc(n),u=h.map((y,p)=>(y-x[p])/L[p]);
       if(Math.max(...u.map(Math.abs))>1.2)continue;
       let e=Array.from({length:v},(_,b)=>d[0]*R[3*i][b]+d[1]*R[3*i+1][b]+d[2]*R[3*i+2][b]);
       let score=T.dot(u,u)+(opts.price??0)*T.dot(e,e);
       rank.push({id,d,e,score,h});
    }
    rank.sort((a,b)=>a.score-b.score);
    let seen=[],out=[];
    for(let row of rank){
       if(seen.some(q=>Math.abs(row.h[0]-q[0])<.000015&&Math.abs(row.h[1]-q[1])<.03&&Math.abs(row.h[2]-q[2])<.00005))continue;
       seen.push(row.h);out.push(row);
       if(out.length>=sizes[i])break;
    }
    return out;
 });
 if(lists.some(a=>!a.length))throw Error('empty list '+lists.map(a=>a.length));
 const tree=pts=>{
   let lo=new Float64Array(v).fill(Infinity),hi=new Float64Array(v).fill(-Infinity);
   for(let p of pts)for(let i=0;i<v;i++){
      let u=p.e[i];if(u<lo[i])lo[i]=u;if(u>hi[i])hi[i]=u;
   }
   if(pts.length<=10)return {lo,hi,pts};
   let k=0;for(let i=1;i<v;i++)if(hi[i]-lo[i]>hi[k]-lo[k])k=i;
   pts.sort((a,b)=>a.e[k]-b.e[k]);
   let j=pts.length>>1;
   return {lo,hi,k,x:pts[j].e[k],a:tree(pts.slice(0,j)),b:tree(pts.slice(j))};
 };
 let pts=[];
 for(let a of lists[0])for(let b of lists[1])pts.push({a,b,e:a.e.map((u,i)=>u+b.e[i])});
 let index=tree(pts),worst=Infinity,rows=[],visits=0,leaves=0,queries=0,updates=0;
 for(let c of lists[2])for(let d of lists[3])for(let e of lists[4]){
    if(visits>(opts.maxVisits??5e6))break;
    let t=c.e.map((u,i)=>-u-d.e[i]-e.e[i]-(M.bias?.[i]||0));queries++;
    function recur(node){
       let near=0;visits++;
       for(let i=0;i<v;i++){
          let z=t[i],h=z<node.lo[i]?z-node.lo[i]:z>node.hi[i]?z-node.hi[i]:0;
          near+=h*h;if(near>worst)return;
       }
       if(node.pts){
          for(let p of node.pts){
             leaves++;
             let y=0;
             for(let j=0;j<v&&y<worst;j++)y+=(t[j]-p.e[j])**2;
             if(!(y<worst))continue;
             let seq=[p.a,p.b,c,d,e],ids=seq.map(x=>x.id),delta=seq.flatMap(x=>x.d);
             let dz=M.z.map((_,j)=>(M.g0?.[j]||0)+delta.reduce((s,u,k)=>s+u*M.dz[k][j],0));
             let con=M.p.con.map((u,j)=>u+(M.margin0?.[j]||0)+delta.reduce((s,x,k)=>s+x*M.sensitivity[k][j],0));
             let violation=Math.sqrt(con.reduce((s,x)=>s+Math.min(0,x)**2,0));
             let score=y+(opts.fee??0)*violation**2;
             if(!(score<worst))continue;
             rows.push({ids,delta,dz,score,loss:y,violation});
             rows.sort((a,b)=>a.score-b.score);
             if(rows.length>keep)rows.pop();
             if(rows.length===keep)worst=rows[keep-1].score;
             updates++;
          }
       }else{
          let q=t[node.k]<node.x;recur(q?node.a:node.b);recur(q?node.b:node.a);
       }
    }
    recur(index);
 }
 return {opts,sizes:lists.map(a=>a.length),queries,visits,leaves,updates,combinations:lists.reduce((s,l)=>s*l.length,1),rows,elapsedMs:Date.now()-date};
}
function actionSeed(S,C,M,row,frac=1,project=true){
 let T=makeTools(false),ns=S.ns.map(a=>a.slice()),al=S.al.map(a=>a.slice());
 let glass=S.glass?.slice()||S.ns.map(()=>null);
 for(let k of [0,2,7])if(!glass[k])glass[k]='MISC:Rubin-grey';
 for(let i=0;i<M.indices.length;i++){
    let k=M.indices[i],name=row.ids[i],[n,a]=C[name];glass[k]=name;
    ns[k]=n.map((u,j)=>frac===1?u:(u-S.ns[k][j])*frac+S.ns[k][j]);
    al[k]=a.map((u,j)=>frac===1?u:(u-S.al[k][j])*frac+S.al[k][j]);
 }
 let z=M.z.map((u,j)=>u+(project?frac*row.dz[j]:0));
 if(frac===1)for(let k of [0,2,7]){
    let [n,a]=C[glass[k]];ns[k]=n;al[k]=a;
 }
 return {glass,ns,al,phys:Array.from(T.physicalZ(z,ns)),joint:false,frac};
}
function actionMatch(base,S,stage={},keep=false){
 const T=makeTools(false),ledger=book();
 const ref=action(T,base,stage,ledger)(T.bendZ(base.phys));
 const beta=stage.beta??1;
 const fn=action(T,S,stage,ledger,ref.r.map(y=>y*beta));
 let out=T.correct(fn,T.bendZ(S.phys),stage.steps??12,stage.ls??2e-6,stage.limit??.45,stage.age??1);
 if(!out)return {S,stage,ledger,ok:false};
 let [y,p]=keep&&out.best?out.best:[out.z,out.r];
 return {stage,ledger,S:{...S,phys:Array.from(T.physicalZ(y,S.ns))},ok:true,raw:brief(out.raw),result:brief(p),last:brief(out.r),best:brief(out.best?.[1]),checks:out.checks,path:out.path};
}

// Conditional attribution for the physical catalogue absorption. Index,
// geometry, real aiming and wavelengths stay unchanged while all alphas scale
// together over [0,1]. Directional derivatives include energy normalization.
function opacity(S,opts={}){
 const {n=6,m=8,N=256,order=6}=opts,T=makeTools(!!S.joint),env=T.env0();
 const a=T.physicalZ(T.bendZ(S.phys),S.ns),al=S.al;
 const quadrature=[[0,0],...T.gauss(order),[1,0]];
 let rows=[],time=Date.now();
 const v0=()=>new Float64Array(8);
 const l=(o,w)=>Array.from({length:8},(_,i)=>o[5+i]*al[i][w]);
 const disk=T.lattice(N,0,0,n,m);
 for(let th of [0,10,20,30]){
    const waves=[0,1,2].map(w=>T.system(a,S.ns,th,w,env));
    let D=waves.map((Q,w)=>disk.map(([x,y,z,u,t])=>{
       let r=Q.ray(x,y),p=l(r,w);return {u:p.reduce((a,b)=>a+b),p,t};
    }));
    for(let j of [0,1]){
       let W=waves.map((Q,w)=>{
          let shift=20*Q.wl*(N-1)/Math.abs(Q.width[j]),lo=Math.floor(shift),frac=shift-lo;
          let reg=-40*Math.PI*(Q.chief[1-j]-waves[1].chief[1-j]),samples=[];
          for(let g=0;g<=1;g++)for(let [x,y,z,v,t]of T.lattice(N,lo+g,j,n,m)){
              let r=Q.ray(x,y),s=Q.ray(z,v);
              let phase=reg+(Q.width[j]>0?-1:1)*(Q.phase(r)-Q.phase(s));
              let p=Array.from({length:8},(_,i)=>.5*(r[5+i]+s[5+i])*al[i][w]);
              samples.push({t:t*(g?frac:1-frac)/3,u:p.reduce((a,b)=>a+b),p,re:Math.cos(phase),im:Math.sin(phase)});
          }
          return samples;
       });
       let q={th,j,band:[],integral:v0(),amp:v0(),byColor:[v0(),v0(),v0()]};
       let ref=0;
       for(let [f,weight]of quadrature){
          let re=0,im=0,en=0,R=[v0(),v0(),v0()],I=[v0(),v0(),v0()],B=v0();
          let chords=[];
          for(let w=0;w<3;w++){
             let E=0,g=v0();
             for(let o of D[w]){
                let a=o.t*Math.exp(-f*o.u);E+=a;
                for(let k=0;k<8;k++)g[k]+=a*o.p[k];
             }
             for(let k=0;k<8;k++)g[k]/=E;
             if(f===1)chords.push(Array.from(g));
             for(let o of W[w]){
                let a=o.t*Math.exp(-f*o.u)/E;
                re+=a*o.re;im+=a*o.im;en+=a;
                for(let k=0;k<8;k++){
                   let b=a*(g[k]-o.p[k]);B[k]+=b;
                   R[w][k]+=b*o.re;I[w][k]+=b*o.im;
                }
             }
          }
          let M=Math.hypot(re,im),loss=(1-M)**2/8,base=(1-en)**2/8;
          let scale=-(1-M)/(4*M),d=v0(),u=v0();
          for(let i=0;i<8;i++){
             for(let w=0;w<3;w++){
                let x=scale*(re*R[w][i]+im*I[w][i]);d[i]+=x;q.byColor[w][i]+=weight*x;
             }
             u[i]=-(1-en)*B[i]/4;
             q.integral[i]+=weight*d[i];q.amp[i]+=weight*u[i];
          }
          if(f===0)q.clear={loss,base};
          if(f===1)q.full={loss,base,chords,slope:Array.from(d),ampSlope:Array.from(u)};
       }
       q.byColor=q.byColor.map(v=>Array.from(v));
       q.integral=Array.from(q.integral);q.amp=Array.from(q.amp);
       q.err=q.full.loss-q.clear.loss-q.integral.reduce((a,b)=>a+b);
       q.ampErr=q.full.base-q.clear.base-q.amp.reduce((a,b)=>a+b);
       rows.push(q);
    }
 }
 let byField=[0,10,20,30].map(t=>rows.filter(q=>q.th===t));
 const total=g=>rows.reduce((s,o)=>s+g(o),0);
 let totalFull=total(o=>o.full.loss),totalClear=total(o=>o.clear.loss);
 let summed={};
 for(let [k,g]of [['integral',o=>o.integral],['amp',o=>o.amp],['slope',o=>o.full.slope]]){
    summed[k]=Array.from({length:8},(_,i)=>total(o=>g(o)[i]));
 }
 return {opts,rows,totalFull,totalClear,summed,sumCheck:total(o=>Math.abs(o.err)),ampCheck:total(o=>Math.abs(o.ampErr)),elapsedMs:Date.now()-time,
         ledger:Object.fromEntries(['launched','aimed','hits','completed'].map(k=>[k,env[k]]))};
}

// Finite transfer between two full systems at identical normalized pupil
// points. Change the optical-depth function along the straight segment,
// holding one complete wave/registration/width model fixed. Repeat in
// the other order and average the two pathwise effects.
function depthPath(S0,S1,which=0,opt={}){
 const {n=6,m=8,N=256,order=5}=opt;
 const t0=Date.now(),both=[S0,S1],Z=both.map(S=>makeTools(!!S.joint));
 if(S0.joint||S1.joint)throw Error('E5/E6 air branch only');
 const A=both.map((S,i)=>Z[i].physicalZ(Z[i].bendZ(S.phys),S.ns));
 const env=Z.map(T=>T.env0()),T=Z[which];
 const labels=['E1','E2','E4','E6','E7','E8'];
 for(let k of [3,5])for(let a of ['alpha','ct','frontC','frontR','rearC','rearR','sec'])labels.push('E'+k+a);
 let rows=[],tauError=0;
 const zero=()=>new Float64Array(labels.length),sag=(c,r)=>c*r*r/(1+Math.sqrt(1-(c*r)**2));
 const quad=[[0,0],...T.gauss(order),[1,0]];
 for(let th of [0,10,20,30]){
    let W=both.map((S,i)=>[0,1,2].map(w=>Z[i].system(A[i],S.ns,th,w,env[i])));
    function trace(w,x,y){
       let v=W.map(t=>t[w].trace(x,y,new Float64Array(31))),d=zero(),u=0,h=0;
       for(let i=0;i<8;i++){u+=S0.al[i][w]*v[0][5+i];h+=S1.al[i][w]*v[1][5+i]}
       let j=0;
       for(let k of [0,1,3,5,6,7])d[j++]=S1.al[k][w]*v[1][5+k]-S0.al[k][w]*v[0][5+k];
       for(let k of [2,4]){
          let i=2*k,alpha=.5*(S1.al[k][w]+S0.al[k][w]);
          let E=A.map((a,b)=>a[16+i]+sag(a[i+1],v[b][16+i])-sag(a[i],v[b][15+i]));
          let sec=E.map((z,b)=>v[b][5+k]/z),H=.5*(sec[0]+sec[1]);
          d[j++]=.5*(v[0][5+k]+v[1][5+k])*(S1.al[k][w]-S0.al[k][w]);
          d[j++]=alpha*H*(A[1][16+i]-A[0][16+i]);
          for(let q of [i,i+1]){
             let c=A[0][q],e=A[1][q],a=v[0][15+q],b=v[1][15+q];
             let sg=alpha*H*(q===i?-1:1)*.5;
             let aa=sag(c,a),ab=sag(c,b),ba=sag(e,a),bb=sag(e,b);
             d[j++]=sg*((ba-aa)+(bb-ab));d[j++]=sg*((ab-aa)+(bb-ba));
          }
          d[j++]=alpha*.5*(E[0]+E[1])*(sec[1]-sec[0]);
       }
       tauError=Math.max(tauError,Math.abs(h-u-d.reduce((s,t)=>s+t,0)));
       return {u,d,h:h-u,v:v[which]};
    }
    let disk=[0,1,2].map(w=>T.lattice(N,0,0,n,m).map(([x,y,z,q,t])=>({...trace(w,x,y),t})));
    for(let j of [0,1]){
       let overlap=W[which].map((Q,w)=>{
          let delta=20*Q.wl*(N-1)/Math.abs(Q.width[j]),lo=Math.floor(delta),f=delta-lo;
          let reg=-40*Math.PI*(Q.chief[1-j]-W[which][1].chief[1-j]),pairs=[];
          for(let g of [0,1])for(let [x,y,z,q,t]of T.lattice(N,lo+g,j,n,m)){
             let r=trace(w,x,y),s=trace(w,z,q);
             let phi=reg+(Q.width[j]>0?-1:1)*(Q.phase(r.v)-Q.phase(s.v));
             let d=r.d.map((p,i)=>.5*(p+s.d[i]));
             pairs.push({u:(r.u+s.u)*.5,h:(r.h+s.h)*.5,d,re:Math.cos(phi),im:Math.sin(phi),t:t*(g?f:1-f)/3});
          }
          return pairs;
       });
       let effect=zero(),colors=[zero(),zero(),zero()],loss=[];
       for(let [x,weight]of quad){
          let re=0,im=0,r=[zero(),zero(),zero()],s=[zero(),zero(),zero()];
          for(let w of [0,1,2]){
             let mu=zero(),E=0;
             for(let y of disk[w]){
                let a=y.t*Math.exp(-y.u-x*y.h);E+=a;
                for(let i=0;i<mu.length;i++)mu[i]+=a*y.d[i];
             }
             for(let i=0;i<mu.length;i++)mu[i]/=E;
             for(let y of overlap[w]){
                let a=y.t*Math.exp(-y.u-x*y.h)/E;
                re+=a*y.re;im+=a*y.im;
                for(let i=0;i<mu.length;i++){
                   let b=a*(mu[i]-y.d[i]);r[w][i]+=b*y.re;s[w][i]+=b*y.im;
                }
             }
          }
          let M=Math.hypot(re,im);
          if(weight===0)loss.push((1-M)**2/8);
          let q=weight*(M-1)/(4*M);
          for(let w=0;w<3;w++)for(let i=0;i<effect.length;i++){
             let v=q*(re*r[w][i]+im*s[w][i]);effect[i]+=v;colors[w][i]+=v;
          }
       }
       rows.push({th,j,loss,effect:Array.from(effect),colors:colors.map(x=>Array.from(x)),check:loss[1]-loss[0]-effect.reduce((u,v)=>u+v,0)});
    }
 }
 let add=f=>rows.reduce((r,o)=>r+f(o),0);
 return {which,opt,labels,rows,check:add(o=>Math.abs(o.check)),tauError,effect:labels.map((k,j)=>add(o=>o.effect[j])),scores:[0,1].map(i=>add(o=>o.loss[i])),elapsedMs:Date.now()-t0,
       ledger:env.map(e=>Object.fromEntries(['launched','aimed','hits','completed'].map(k=>[k,e[k]])))};
}
function depthSplit(S0,S1,opt={}){
 const a=depthPath(S0,S1,0,opt),b=depthPath(S0,S1,1,opt);
 const optical=.5*(b.scores[0]-a.scores[0]+b.scores[1]-a.scores[1]);
 const effect=Object.fromEntries(a.labels.map((l,j)=>[l,.5*(a.effect[j]+b.effect[j])]));
 return {a,b,optical,effect,check:b.scores[1]-a.scores[0]-optical-Object.values(effect).reduce((s,v)=>s+v,0)};
}

// Conditional limit for the negative-y outer blue meridional ray. R is the
// physical radius of the marked stop; u is the signed positive transverse
// slope inside E3 on approach to that stop.
function frontCap(S,th=30,w=0){
 const Z=makeTools(false),a=Z.physicalZ(Z.bendZ(S.phys),S.ns),env=Z.env0();
 const r=Z.system(a,S.ns,th,w,env).trace(0,-1,new Float64Array(39));
 let R=a[32],u=r[35]/r[36],n=S.ns[2][w],t=a[20],b=1/a[5],s=R/b;
 const sag=(c,y)=>c*y*y/(1+Math.sqrt(1-c*c*y*y));
 let gamma=Math.atan(u),numax=Math.asin(1/n)-gamma;
 function atNu(nu){
    let lo=R*1.00000000001,hi=3*R;
    for(let j=0;j<65;j++){
       let q=.5*(lo+hi),f=q*(1-u*Math.tan(nu/2))-R-u*(t+sag(1/q,R));
       if(f>0)hi=q;else lo=q;
    }
    const q=.5*(lo+hi),c5=1/q,c4=-Math.sin(nu)/q;
    const sc=(c,r)=>r*r/(Math.sqrt(1-(c*r)**2)*(1+Math.sqrt(1-(c*r)**2)));
    let root=Math.sqrt(1-c4*c4*q*q),sr=c4*q/root;
    let slope=u*sc(c4,q)/(q*q*(1+u*sr)+u*sc(c5,R));
    return {nu,angle:(nu+gamma)*180/Math.PI,rho:q,c4,c5,slope,airCos:Math.sqrt(Math.max(0,1-(n*Math.sin(nu+gamma))**2))};
 }
 const atC=c=>{
    let lo=0,hi=numax;
    for(let i=0;i<50;i++){
       let x=.5*(lo+hi);if(atNu(x).c4>c)lo=x;else hi=x;
    }
    return atNu(.5*(lo+hi));
 };
 return {R,u,gamma,t,n,c4:a[4],c5:a[5],rho:r[19],rCap:b,frontL:r[7],reverseCritical:Math.asin(1/n),numax,
          bound:atNu(numax),scan:[a[4],-.035,-.04,-.045,-.048,-.05,-.052].map(atC)};
}

function apertureChord(S,opt={}){
 let {N=256,n=6,m=8}=opt,Z=makeTools(false),a=Z.physicalZ(Z.bendZ(S.phys),S.ns);
 let cap=frontCap(S),base=Z.snap(a,S.ns,S.al,N,n,m,Z.env0()),out=[];
 let offset=cap.scan[0].c5-a[5];
 for(let y of cap.scan){
    let env=Z.env0();
    let chord={t:a[20],c4:y.c4,c5:y.c5-offset,air:1,rho:0};
    env.virtualDepth=chord;
    try{
      let result=Z.snap(a,S.ns,S.al,N,n,m,env);
      for(let deg=0;deg<=30;deg+=2)for(let w of [0,1,2]){
         let Q=Z.system(a,S.ns,deg,w,env);
         for(let j=1;j<24;j++){
           let t=Math.PI*j/24;Q.ray(Math.sin(t),Math.cos(t));
         }
      }
      let field=result.components.map((r,i)=>((1-r.M)**2-(1-base.components[i].M)**2)/8);
      out.push({chord,field,score:result.score,flux:result.flux,delta:result.score-base.score,margin:1/chord.c5-chord.rho,
          rays:env.launched,aimed:env.aimed,hits:env.hits});
    }catch(e){out.push({chord,error:String(e)})}
 }
 return {virtual:true,opt,score:base.score,out};
}

function fixedCurve(S,target,stage={},base=S){
 const {mode='action',n=2,m=5,index=4,steps=12,ls=1e-6,limit=.45,age=3,keep=false}=stage;
 let start=Date.now(),T=makeTools(false),z=T.bendZ(S.phys),ledger=book();
 let delta=100*target-z[index];
 if(index===4){z[3]+=(stage.neighbor??1)*delta;z[5]+=(stage.outgoing??.18)*delta}
 z[index]=100*target;
 let packed=z.filter((v,i)=>i!==index);
 const expand=y=>[...y.slice(0,index),100*target,...y.slice(index)];
 let fn;
 if(mode==='action'){
    let ref=action(T,base,stage,ledger)(T.bendZ(base.phys));
    fn=action(T,S,stage,ledger,ref.r.map(x=>x*(stage.beta??1)));
 }else fn=measure(T,S,ledger,stage);
 let state=T.correct(x=>fn(expand(x)),packed,steps,ls,limit,age);
 if(!state)return {target,stage,ledger,S,ok:false};
 let [x,p]=keep&&state.best?state.best:[state.z,state.r];
 let physical=Array.from(T.physicalZ(expand(x),S.ns));
 let out={target,stage,ledger,S:{...S,phys:physical},ok:true,raw:brief(state.raw),result:brief(p),last:brief(state.r),best:brief(state.best?.[1]),checks:state.checks,path:state.path,ms:Date.now()-start};
 return out;
}

// Preserve the d-line matrix from just after the E2 entrance to just
// before the E3 exit. Impose a true air layer with a positive reserve
// at its closest point. The original mechanical shared radius is the
// provisional edge; recalculate after actual 3-D aiming.
function carrier(S,n2,c4,R,eps=.0003){
 let a=S.phys,n=S.ns[1][1],m=S.ns[2][1];
 let h=a[19],p0=(1-n)*a[3],q0=(m-1)*a[4],K=p0+q0-h*p0*q0;
 let q=(m-1)*c4,U=a[18]/n,V=a[20]/m;
 let sag=(c,r)=>c*r*r/(1+Math.sqrt(1-c*c*r*r));
 let s4=sag(c4,R),eta=1-n2,vertices=[];
 function construct(g,c3,kind){
    if(!(g>=eps-1e-11&&Math.abs(c3*R)<.99999))return;
    if(g+s4-sag(c3,R)<eps-1e-9)return;
    let p=(1-n2)*c3,u=U+(h*q0-g*q)/K,v=V+(h*p0-g*p)/K;
    let k=p+q-g*p*q;
    const matrix=(u,v,h,p,q)=>[1-h*p-v*(p+q-h*p*q),u*(1-h*p)+h+v*(1-h*q-u*(p+q-h*p*q)),-(p+q-h*p*q),1-h*q-u*(p+q-h*p*q)];
    let old=matrix(U,V,h,p0,q0),proposed=matrix(u,v,g,p,q);
    let closure=Math.max(...old.map((x,i)=>Math.abs(proposed[i]-x)));
    if(closure>2e-10)return;
    vertices.push({kind,K,c3,c4,g,t2:n2*u,t3:m*v,gap:g+s4-sag(c3,R),n2,R,closure,dt:n2*u+g+m*v-(a[18]+h+a[20])});
 }
 let seed=(K-q)/(eta*(1-eps*q));
 if(seed<=c4+1e-12)construct(eps,seed,'vertex');
 let a2=K-q+2*eta*q,a1=-2*eta*(1+q*(s4-eps)),a0=(K-q)*R*R;
 let disc=a1*a1-4*a0*a2;
 if(disc>=0){
    let z=-.5*(a1+(a1>=0?1:-1)*Math.sqrt(disc));
    for(let y of [z/a2,a0/z])if(Math.abs(y)<R){
       let g=y-s4+eps,c3=2*y/(R*R+y*y);
       construct(g,c3,'edge');
    }
 }
 return vertices;
}
function carrierScan(S,C,opt={}){
 let Z=makeTools(false),env=Z.env0(),a=Z.physicalZ(Z.bendZ(S.phys),S.ns);
 for(let deg of [0,10,20,30])for(let w=0;w<3;w++)Z.system(a,S.ns,deg,w,env);
 let R=Z.mechanics(a,env).R[4],n=S.ns[1],target=a[4];
 function spec(x,ref){
   let b=S.ns[2],y=[];
   for(let j=0;j<3;j++){
      let m=ref?n[j]:x.new[j],p=(1-m)*(ref?a[3]:x.c3),q=(b[j]-1)*(ref?a[4]:x.c4);
      let g=ref?a[19]:x.g,u=(ref?a[18]:x.t2)/m,v=(ref?a[20]:x.t3)/b[j];
      let K=p+q-g*p*q,A=1-g*p-v*K,D=1-g*q-u*K,B=u*(1-g*p)+g+v*(1-g*q-u*K);
      let L=(n[1]-1)/(ref?n[1]-1:x.new[1]-1)*a[2]*(m-1);
      y.push([A-B*L,B,-K-D*L,D]);
   }
   return y;
 }
 let Y=spec(null,true);
 let curve=[1.62,1.67,1.7,1.72,1.73,1.735,n[1],1.742,1.745,1.75,1.76,1.78,1.82].map(v=>carrier(S,v,target,R)[0]);
 let rows=[],all=0,matched=0,thick=0;
 for(let [key,[nu,al]]of Object.entries(C)){
    if(nu[1]<1.59||nu[1]>1.9)continue;
    all++;
    let h=carrier(S,nu[1],target,R)[0];if(!h)continue;
    matched++;if(h.t2<2||h.t3<2)continue;
    thick++;
    let d=spec({...h,new:nu},false).map((v,j)=>v.map((u,k)=>u-Y[j][k]));
    let X=0;
    for(let j of [0,2]){
       let [A,B,C,D]=d[j];X+=(7*A)**2+(.6*B)**2+(7*C*24)**2+(.6*D*24)**2;
    }
    rows.push({key,nu,score:Math.sqrt(X),d,...h});
 }
 rows.sort((a,b)=>a.score-b.score);
 return {all,matched,thick,curve,R,target,top:rows.slice(0,30)};
}

// Carry both E3 centre thickness and edge gap reserve across an E2 index
// perturbation. H = gp fixes the E3 centre thickness. Solve the remaining
// scalar edge equation (only its physically forward local branch).
function carrierCt(S,n,R,eps=.0003){
 let a=S.phys,m=S.ns[2][1],h=a[19],p=(1-S.ns[1][1])*a[3],q=(m-1)*a[4];
 let H=h*p,K=p+q-H*q;
 let sag=(c,r)=>c*r*r/(1+Math.sqrt(1-c*c*r*r));
 function residual(u){
    let x=u/(1-n),y=(K-u)/((1-H)*(m-1)),g=H/u;
    return g+sag(y,R)-sag(x,R)-eps;
 }
 let lo=K,hi=Math.min((n-1)/R,(1-H)*(m-1)/R+K)*.99999;
 if(!(residual(lo)>0&&residual(hi)<0))return null;
 for(let i=0;i<64;i++){
    let u=.5*(lo+hi);if(residual(u)>0)lo=u;else hi=u;
 }
 const u=.5*(lo+hi),c4=(K-u)/((1-H)*(m-1));
 return carrier(S,n,c4,R,eps)[0]||null;
}
function carrierTrace(S,C,opts={}){
 let t0=Date.now(),Z=makeTools(false),env=Z.env0(),a=Z.physicalZ(Z.bendZ(S.phys),S.ns);
 for(let deg of [0,10,20,30])for(let w of [0,1,2])Z.system(a,S.ns,deg,w,env);
 let R=Z.mechanics(a,env).R[4],n=S.ns[1],ledger=book();
 let counts={chosen:0,shapes:0,traced:0},rows=[];
 for(let [key,[nu,al]]of Object.entries(C)){
    if(Math.abs(nu[1]-n[1])>.06)continue;
    let V=(nu[1]-1)/(nu[0]-nu[2]);
    if(Math.abs(V-(n[1]-1)/(n[0]-n[2]))>10)continue;
    counts.chosen++;
    for(let keep of [false,true]){
       let p=keep?carrierCt(S,nu[1],R):carrier(S,nu[1],a[4],R)[0];
       if(!p||p.t3<2)continue;
       counts.shapes++;
       let Q=JSON.parse(JSON.stringify(S)),y=Q.phys;
       y[2]*=(n[1]-1)/(nu[1]-1);y[3]=p.c3;y[4]=p.c4;y[18]=p.t2;y[19]=p.g;y[20]=p.t3;
       Q.ns[1]=nu;Q.al[1]=al;
       let b=measure(Z,Q,ledger,{mode:'rms',n:2,m:4,edge:.03,g:0})(Z.bendZ(y));
       if(!b)continue;
       counts.traced++;
       let violation=Math.sqrt(b.con.reduce((s,x)=>s+Math.min(0,x)**2,0));
       let merit=Math.hypot(b.um,100*violation);
       rows.push({key,keep,nu,um:b.um,slack:b.slack,walk:b.walk,ct:b.ct,violation,merit,p});
    }
 }
 rows.sort((a,b)=>a.merit-b.merit);
 return {counts,ledger,R,elapsedMs:Date.now()-t0,rows:rows.slice(0,25)};
}

export {gen,run,probe,makeTools,measure,book,brief,rearrange,capHeal,cubicRoots,block47,retarget47,build47,search47,front3,frontScan,matrix3,rayWidth,rayReport,action,actionMap,pairAction,actionSeed,actionMatch,opacity,depthPath,depthSplit,frontCap,apertureChord,fixedCurve,carrier,carrierScan,carrierCt,carrierTrace};
