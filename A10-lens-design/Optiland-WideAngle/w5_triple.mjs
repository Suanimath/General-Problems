// Fully sampled finite lag model on small pupil basis. Use from the WideAngle folder.
import fs from 'node:fs';

function inputs(){
 const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
 const glass=read("glass.json"),excluded=read('excluded.json');
 const ab=read("runs/bulk_power.json").known,anchor=read("models/s4ash.json"),ids=anchor.ids;
 const wg=Object.fromEntries(Object.entries(glass).filter(([k])=>!(k in excluded)&&ab[k]));
 let N=ids.slice(4,7).map(k=>wg[k][1]);
 return {wg,ab,ids,N,fix:anchor.physical,grey:wg[ids[2]][1],select:Object.values(wg).map(g=>g[1])};
}
function transport(H,J,A,lambda,r,q,idx,d){
 let L=chol(H.map((row,i)=>row.map((v,j)=>v+(i===j?lambda:0))));
 if(!L||!idx.length)return null;
 let kr=q.r.length,n=d.length;
 let b=Float64Array.from(q.r,(v,i)=>r.r[i]-v);
 for(let i=0;i<n;i++)for(let k=0;k<kr;k++)b[k]+=J[i][k]*d[i];
 let x=triangular(L,J.map(w=>dot(w,b)));
 let U=idx.map(k=>triangular(L,A[k])),sn=U.map(a=>Math.max(1.e-12,Math.sqrt(dot(a,a))));
 let R=U.map((a,i)=>a.map(v=>v/sn[i]));
 let P=chol(R.map((a,k)=>R.map((b,i)=>dot(a,b)+(i==k?1e-11:0))));
 if(!P)return null;
 let v=idx.map((k,i)=>(r.con[k]+dot(A[k],d)-q.con[k])/sn[i]-dot(R[i],x));
 let y=triangular(P,triangular(P,v),true);
 for(let i=0;i<R.length;i++)for(let j=0;j<n;j++)x[j]+=y[i]*R[i][j];
 return triangular(L,x,true);
}
// For the search only. At angle steps >=1 concentrate d-line chiefs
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
 return [...x.slice(0,16).filter((q,i)=>i!==6&&i!==15).map(c=>100*c),
         ...x.slice(16,31).filter((q,i)=>i!==5),x[31]];
}
function physicalZ(z,ns,E=EFs,F=Fs){
 let a=new Float64Array(37);
 let pos=0;
 for(let k=0;k<15;k++)a[k]=(k===6?a[5]:.01*z[pos++]);
 for(let k=0;k<15;k++)a[k+16]=(k===5?0:z[pos++]);
 a[31]=z[pos++];
 let A=1,B=0,C=0,D=1,n=1;
 for(let k=0;k<=15;k++){
    if(k===5)continue;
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
 let radius=Math.max(R[4],R[7]);R.fill(radius,4,8);
 for(let j=0;j<16;j++)if(j!==6){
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
    ttl+=a[i+16];if(i==5||i==15)continue;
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
   if(k===5){if(a[k]!==a[6]||a[k+16]!==0)throw Error('missing joint');continue}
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
          let id=q+(q>5);shot[id]=x*x+y*y;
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
      r.push((1-en)/Math.sqrt(8));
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
        let m=z.slice();m[k]-=h;
        let p=run(m),oh=p?2*h:h;
        p=p||r;
        let u=Float64Array.from(q.r,(v,j)=>(v-p.r[j])/oh);J.push(u);
        for(let j=0;j<q.con.length;j++)A[j][k]=(q.con[j]-p.con[j])/oh;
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
          if(q&&l<3&&norm*t>2e-6){
             let corr=transport(H,J,A,ls,r,q,ans.active,ans.d.map(x=>x*t));
             if(corr&&Math.max(...Array.from(corr,Math.abs))<Math.max(1.e-4,.65*norm*t)){
                let w=a.map((v,j)=>v+corr[j]),p1=run(w);
                if(p1&&m(p1)<m(q)){a=w;q=p1}
             }
          }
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
       r.push((1-en)/Math.sqrt(8));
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
   if(k!=3)a[2*k]*=ratio;
   a[2*k+1]*=ratio;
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
    let plus;
    for(let sgn of [1,-1]){
       if(d<0){
          let a=z.slice();a[k]+=h;
          p=fn(a,S);
       }else{
          let i=Math.floor(d/6),v=ss[i].slice();v[d%6]+=h;
          let X=transferX(S,T,{[slots[i]]:spectral(v)});
          p=fn(bendZ(X.phys),X);
       }
       if(!p)throw Error("central path");if(sgn===1){plus=p;h=-h}
    }
    if(!p||p.r.length!=r.length)throw Error('differential');
    J.push(Float64Array.from(p.r,(v,i)=>(v-plus.r[i])/(2*h)));
    D.push(Float64Array.from(g,(v,i)=>(p.con[i]-plus.con[i])/(2*h)));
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
    return {pred,stat,gap,complement,active,lower,primal,coeff:Array.from(coeff),d:Array.from(ans.d),size:Math.max(...Array.from(ans.d,Math.abs)),it:ans.it};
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
}// At each point get a dual-feasible affine support of the sensitivity value
// function minus the Schur quadratic. Applies to a fixed local optical model.
function prefixScan(sys,cat,ridge,limit,cap){
 let model=form(sys,ridge),L=sys.ss.length*6;
 if(L!==12)throw Error('pair only');
 let start=Date.now(),n=cat.length;
 const {K}=model;
 let a=cat.map(q=>q.q.map((v,i)=>v-sys.ss[0][i]));
 let b=cat.map(q=>q.q.map((v,i)=>v-sys.ss[1][i]));
 let block=(x,u)=>dot(x,x.map((z,i)=>2*K[0][u+i]+dot(K[u+i].slice(u,u+6),x)));
 let p=b.map(q=>block(q,7));
 let base=new Float64Array(n*n),bound=new Float64Array(n*n),active=new Int32Array(n*n);
 let top=[],pairs=n*n,pivots=[],covered=0,cutoff=cap,work=0;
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
 let expanded=[];let invalid=0,debts=[];
 for(let it=0;it<limit;it++){
    let l=cand.coeff.slice(1,7),u=cand.coeff.slice(7);
    let lq=a.map(t=>dot(t,l)+cand.coeff[0]),uq=b.map(t=>dot(t,u));
    let kept=0,min=Infinity,jj=-1;work+=live;
    for(let q=0;q<live;q++){
       let k=active[q],i=(k/n)|0,j=k-i*n;
       let val=Math.max(bound[k],base[k]+lq[i]+uq[j]);
       if(val>cutoff+1.e-11)continue;
       bound[k]=val;
       active[kept++]=k;
       if(val<min){min=val;jj=k}
    }
    live=kept;
    if(!live){floor=live?min:cutoff;break}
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
    if(cand.lower<=cutoff+1.e-11)expanded.push([jj,Math.max(min,cand.lower)]);bound[jj]=Infinity;covered++;
 }
 for(let i=0;i<live;i++){let u=active[i];if(bound[u]<Infinity)expanded.push([u,bound[u]])}return {expanded,n,pairs,live,ridge,stat,pivots,top,covered,work,floor,invalid,debt:invalid?Math.min(...debts):null,elapsed:Date.now()-start};
}
function profile(sys,T,cat,fix,pair,open,ridge=3.e-7,bound=.00288,limit=24,planes=36){
 // Quadratic ridge is applied to dx in camera units, and each selected
 // free (third) material displacement in scaled coordinates.
 let a=restrict(sys,T,fix),poly=normals(cat,947,planes),model=eliminate(a,pair,open,poly),
     q=prefixScan(model,cat,ridge,limit,bound);
 return q;
}function triple(sys,T,cat,fix,pair,third,ridge=3e-7,ceiling=.002879,limit=48,keep=6,full=120,count=58,max=1600000){
 let start=Date.now(),n=cat.length;
 let pre=profile(sys,T,cat,fix,pair,[third],ridge,ceiling,limit,count);
 if(pre.expanded.length*n>50000000)return {overflow:true,n0:pre.expanded.length*n,stage:0};
 let free=[...pair,third],u=eliminate(restrict(sys,T,fix),free,[],[]);
 let r=[1,1,1,.01,.005,.005],h=u.z.length+12;
 for(let j=0;j<6;j++)u.H[h+j][h+j]+=ridge/(r[j]*r[j]);
 let m=form(u,ridge),{K}=m;
 let aa=u.ss.map(z=>cat.map(t=>t.q.map((v,i)=>v-z[i])));
 let left=pre.expanded.map(([k])=>aa[0][Math.floor(k/n)].concat(aa[1][k%n])),right=aa[2];
 let cap=ceiling,scan=pre.expanded.length*n,len=Math.min(scan,max),indices=new Float64Array(len),base=new Float64Array(len),bound=new Float64Array(len),sz=0;
 let blk=(x,j)=>dot(x,x.map((v,i)=>2*K[0][i+j]+dot(x,K[j+i].slice(j,j+x.length))));
 let a=right.map(x=>blk(x,13));
 let cand=m.inner(new Array(18).fill(0)),b=cand.coeff,terms=right.map(x=>dot(x,b.slice(13)));
 for(let i=0;i<left.length;i++){
    const l=left[i],z=K[0][0]+blk(l,1),c=b[0]+dot(l,b.slice(1,13)),v=K.slice(13).map(t=>2*dot(t.slice(1,13),l));
    for(let j=0;j<n;j++){
       const x=right[j],q=z+a[j]+x[0]*v[0]+x[1]*v[1]+x[2]*v[2]+x[3]*v[3]+x[4]*v[4]+x[5]*v[5];
       const lower=Math.max(q,q+c+terms[j],pre.expanded[i][1]);
       if(lower>cap+1e-11)continue;
       if(sz>=len)return {overflow:true,n0:scan,stage:1};
       indices[sz]=i*n+j;base[sz]=q;bound[sz]=lower;sz++;
    }
 }
 let first=sz,top=[],it=0,invalid=0,maxGap=0,minPrimal=0,debt=Infinity,tree=[],work=scan,lowest=Infinity;

 for(;it<full&&sz>0;it++){
    let l=b.slice(1,13),r=b.slice(13),t=left.map(x=>dot(l,x)+b[0]),e=right.map(x=>dot(r,x));
    let next=0,k=-1;lowest=Infinity;work+=sz;
    for(let j=0;j<sz;j++){
       let id=indices[j],q=Math.max(bound[j],base[j]+t[Math.floor(id/n)]+e[id%n]);
       if(q>cap+1e-11)continue;
       indices[next]=id;base[next]=base[j];bound[next]=q;
       if(q<lowest){lowest=q;k=next}
       next++;
    }
    sz=next;
    if(k<0)break;
    let id=indices[k],y=id%n,x=Math.floor(id/n),ij=pre.expanded[x][0];
    let v=m.inner(left[x].concat(right[y])),gap=Math.abs(v.primal-v.lower);
    b=v.coeff;
    if(v.primal+1e-9<lowest&&v.gap>=-1.e-7)throw Error('prefix lower inconsistent');
    tree.push([sz,lowest,v.primal]);
    if(v.gap< -1.e-7||gap>1.e-8||v.stat>1.e-7){
       invalid++;debt=Math.min(debt,lowest);
    }else{
       minPrimal=Math.min(minPrimal,v.gap);maxGap=Math.max(maxGap,gap);
       let ids=[cat[Math.floor(ij/n)].key,cat[ij%n].key,cat[y].key];
       top.push({...v,ids});top.sort((a,b)=>a.primal-b.primal);top=top.slice(0,keep);
       if(top.length===keep)cap=Math.min(cap,top[keep-1].primal);
    }
    sz--;indices[k]=indices[sz];base[k]=base[sz];bound[k]=bound[sz];
 }
 return {lock:fix,free,ridge,cap,ceiling,lowest,live:sz,scan,first,it,top,work,tree,
   invalid,debt,preN:pre.expanded.length,preWork:pre.work,preSteps:pre.covered,maxGap,minPrimal,elapsed:Date.now()-start};
}function fixedLift(sys,ridge=2.e-7){
 const n=sys.z.length,H=sys.H.slice(0,n).map(r=>r.slice(0,n)),q=dualstep(H,sys.c.slice(0,n).map(x=>-x),sys.g,sys.A,ridge);
 let active=q.active.filter(i=>q.mu[i]>1.e-11);
 let L=chol(H.map((row,i)=>row.map((v,k)=>v+(i==k?ridge:0))));
 const U=active.map(i=>triangular(L,sys.A[i])),sn=U.map(x=>Math.sqrt(dot(x,x)));
 let R=U.map((x,i)=>x.map(v=>v/sn[i])),P=chol(R.map(x=>R.map(y=>dot(x,y))));
 if(!P)throw Error("active independent");
 let err=0,tangent=0;
 let directions=sys.H.slice(n).map((row,j)=>{
    let x=triangular(L,row.slice(0,n)).map(v=>-v);
    let y=triangular(P,triangular(P,active.map((i,k)=>-sys.B[i][j]/sn[k]-dot(R[k],x))),true);
    for(let k=0;k<active.length;k++)for(let i=0;i<n;i++)x[i]+=R[k][i]*y[k];
    let vec=Array.from(triangular(L,x,true)),mu=Array.from(y,(v,i)=>v/sn[i]);
    for(let i=0;i<n;i++){
       let r=dot(H[i],vec)+ridge*vec[i]+row[i];
       for(let a=0;a<active.length;a++)r-=sys.A[active[a]][i]*mu[a];
       err=Math.max(err,Math.abs(r));
    }
    for(let k of active)tangent=Math.max(tangent,Math.abs(dot(sys.A[k],vec)+sys.B[k][j]));
    return {vec,mu};
 });
 return {directions,active,multipliers:active.map(i=>q.mu[i]),err,tangent};
}
function lagCurvature(sys,T,ridge=2.e-7,amplitude=.012,sites=null){
 let start=Date.now(),F=fixedLift(sys,ridge),u=sys;
 const n=u.z.length,p=u.c.length-n,S=sys.S,M=moment(...u.order);
 const book={calls:0,rays:0,aims:0,rejected:0};
 function point(x){
    let z=u.z.map((v,i)=>v+x[i]),dict={};
    for(let b=0;b<u.slots.length;b++){
      let q=u.ss[b].map((t,j)=>t+x[n+6*b+j]);
      dict[u.slots[b]]=spectral(q);
    }
    let B=transferX(S,T,dict);
    z=z.map((v,i)=>v+(bendZ(B.phys)[i]-u.z[i]));
    let a=judgeZ(z,B,M,book,u.resolution,u.span);
    if(!a)throw Error('lag path outside');
    return a;
 }

 let ref=point(new Array(n+p).fill(0)),drv=F.directions.map((t,j)=>t.vec.concat(u.c.slice(n).map((x,i)=>i==j?1:0)));
 let steps=drv.map((x,i)=>{
    let a=i%6<3?1.:.025;
    return amplitude/Math.max(1/a,...x.map(Math.abs),Math.sqrt(Math.max(0,dot(x,u.H.map(y=>dot(y,x)))))*50);
 });
 let lagJumps=0,slope=0;
 function recover(x){
   let q=point(x);
   if(q.dims.some((v,i)=>v!==ref.dims[i]))lagJumps++;
   let a=0,b=0;
   for(let i=0;i<q.r.length;i++)a+=(q.r[i]-ref.r[i])*ref.r[i];
   for(let k=0;k<F.active.length;k++){let i=F.active[k];b-=(q.con[i]-ref.con[i])*F.multipliers[k]}
   return [a,b];
 }
 let U=[],V=[],take=drv.map((v,i)=>Boolean(!sites||sites.includes(u.slots[Math.floor(i/6)]))&&i%6<3);
 for(let i=0;i<p;i++){U.push(new Array(p).fill(0));V.push(new Array(p).fill(0))}
 for(let i=0;i<p;i++)if(take[i])for(let j=0;j<=i;j++)if(take[j]){
    let a=drv[i].map(x=>x*steps[i]),b=drv[j].map(x=>x*steps[j]),hi,lo,s=steps[i]*steps[j];
    let plus=a.map((v,k)=>v+b[k]),minus=a.map((v,k)=>v-b[k]);
    if(i===j){
       let pa=recover(a),ma=recover(a.map(v=>-v));
       hi=pa.map((y,k)=>y+ma[k]);lo=[0,0];
       let l=(pa[0]+pa[1]-ma[0]-ma[1])/(2*steps[i]);
       slope=Math.max(slope,Math.abs(l-dot(drv[i],u.c)));
    }else{
       function h(d){let a=recover(d),b=recover(d.map(v=>-v));return a.map((z,k)=>z+b[k])}
       hi=h(plus);lo=h(minus);s*=4;
    }
    U[i][j]=U[j][i]=(hi[0]-lo[0])/s;
    V[i][j]=V[j][i]=(hi[1]-lo[1])/s;
 }
 return {U,V,ridge,amplitude,F,book,steps,slope,lagJumps,elapsed:Date.now()-start};
}
function augmented(sys,C,f=1,g=f,trust=0){
 let n=sys.z.length,H=sys.H.map((a,i)=>a.map((v,j)=>i<n||j<n?v:v+f*C.U[i-n][j-n]+g*C.V[i-n][j-n]+(i===j?trust:0)));
 return {...sys,H};
}
function validateEdge(S,nr=32,na=128,nedge=512,nfield=60){
 // Full set by x reflection, no skip for low absorption. Extra chiefs locate
 // distortion maxima. Independent of the Python search grid.
 let {phys:a,ns}=S,env=env0(),v=new Float64Array(13),pts=[],tic=Date.now();
 for(let [k]of gauss(nr))for(let j=0;j<=na/2;j++){
    let phi=2*Math.PI*j/na;pts.push([Math.sqrt(k)*Math.sin(phi),Math.sqrt(k)*Math.cos(phi)]);
 }
 let outer=[];
 for(let j=0;j<=nedge/2;j++){
   let p=j*2*Math.PI/nedge;outer.push([Math.sin(p),Math.cos(p)]);if(!(j%2))outer.push([.999999*Math.sin(p),.999999*Math.cos(p)]);
 }
 let total=0;
 for(let t=0;t<=nfield;t++)for(let c=0;c<3;c++){
   let theta=t*30/nfield,q=system(a,ns,theta,c,env);
   if(Number.isInteger(theta))for(let [x,y]of pts){q.trace(x,y,v);total++}
   for(let [x,y]of outer){q.trace(x,y,v);total++}
 }
 env.dist.length=0;
 for(let i=1;i<=3000;i++)system(a,ns,i*.01,1,env,true);
 let mx=env.dist.reduce((k,v,i)=>Math.abs(env.dist[k])>=Math.abs(v)?k:i,0);
 let C=mechanics(a,env),mech=C.R,cap=1,edge=100,air=100,pair=100;
 for(let i=0;i<=15;i++){
   if(i===6)continue;
   cap=Math.min(cap,1-Math.abs(a[i])*mech[i]);
   let sag=(j,r)=>a[j]*r*r/(1+Math.sqrt(1-(a[j]*r)**2));
   let d=0;
   for(let j=i+1;j<=15;j++){
      d+=a[j+15];
      if(j===6)continue;
      let r=Math.min(mech[i],mech[j]),t=d+sag(j,r)-sag(i,r);
      pair=Math.min(pair,d,t);
      if(j===i+1||i===5&&j===7){
         if(i%2===0||i===5)edge=Math.min(edge,t);
         else air=Math.min(air,t,d);
      }
   }
 }
 return {nr,na,nedge,nfield,total,launched:env.launched,aimed:env.aimed,walk:env.walk,maxAngle:(mx+1)*.01,
   distortion:env.dist[mx],cap,edge,air,pair,mech,heights:env.h.map(Math.sqrt),ms:Date.now()-tic};
}
// Flat script entry for deterministic replay from each recorded parent.
function table(source) {
 const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
 if(source==='moon'){
    const data=read('runs/w5_unwrapE.json').moonFitA;
    return {...data.state,phys:data.out.detail.phys};
 }
 if(!/^[A-Za-z0-9_]+$/.test(source))throw Error(source);
 return read('runs/w5_'+source+'.json');
}
export {dot,triangular,chol,inputs,table,materialBasis,sample,paired,cut,triple,priceRest,retreat,
        moment,bendZ,design,transferX,system,analytic,judgeZ,unwrapped,form,correct,
        physicalZ,mechanics,env0,dualstep,coords,spectral,eliminate,restrict,
        lagCurvature,augmented,validateEdge,gauss,fixedLift,profile};
if(process.argv[1]?.endsWith('w5_triple.mjs')){
   let T=inputs(),cat=materialBasis(T);
   for(let file of process.argv.slice(2)){
      let opts=JSON.parse(fs.readFileSync(file,'utf8')),S=table(opts.parent),sys=sample(T,S,opts.sites||[1,3,4,5,6],opts.span??1);
      let {ridge=2e-7,pair=[3,5],third=1,fix={},opts3=[.00288,35,8,135,58]}=opts;
      let C=opts.lag?lagCurvature(sys,T,ridge,opts.amplitude??.006):null;
      let m=C?augmented(sys,C,opts.factor??1):sys;
      let q=triple(m,T,cat,fix,pair,third,ridge,...opts3),edge=validateEdge(S);
      console.log(JSON.stringify({opts,q,C,edge,book:sys.book}));
   }
}

