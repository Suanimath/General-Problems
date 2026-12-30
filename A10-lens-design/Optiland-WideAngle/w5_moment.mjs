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
function system(a,ns,th,w,env) {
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
 const chief=ray(0,0),width=[ray(0,1)[3]-ray(0,-1)[3],ray(1,0)[2]-ray(-1,0)[2]];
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
       let re=0,im=0,en=0,phase=[],amp=[];
       for(let w=0;w<3;w++){
          let S=waves[w],{W,A,E}=Z[w],L=20*S.wl*(N-1)/Math.abs(S.width[j]),lo=Math.floor(L),f=L-lo;
          let reg=-40*Math.PI*(S.chief[1-j]-waves[1].chief[1-j]);
          dims.push(lo);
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
       for(let k=0;k<phase.length;k++)r.push(Math.sqrt(c*amp[k]/8)*Math.sin(.5*(phase[k]-ang)));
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
}
export {physicalZ,bendZ,system,moment,analytic,snap,env0,mechanics,dot,dualstep,correct,chol,triangular};
const inputs={"states":{"base":{"phys":[0.019727314896025316,0.0568431946107585,0.054258341536372844,0.001757626268933804,0.005162840478913019,0.18027562789362747,0.18027562789362747,-0.12063709386777663,-0.11848049412835056,0.013474423396819347,0.02572090893879221,-0.052779112334248396,0.014403992496067244,-0.02080615872797434,-0.06478918919417714,0.03767033543538801,2.00005999948381,25.461955463519306,3.1370282360443724,5.265173599804705,2.0000599945788444,0,10.217175700600498,0.019113356781490357,2.000059999709835,0.3121215444580962,3.2739037864589595,4.762179460317458,2.4349152458940364,5.116013614505539,2.000059999987017,12.000059999986815,4.21873039214316,0.5,0.772069802722029,1.3631953326229416,28.023180181863975],"ns":[[1.738441525139053,1.729162739154375,1.7251012498897393],[1.7046285593993775,1.6889298828564048,1.6825195120103387],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5243539635973122,1.5182289181628896,1.5155558172707841],[1.9545220354963173,1.9228589878444673,1.9103334459085144],[1.7037986863708283,1.6956025815002005,1.6920202654880485],[2.1956190769167834,2.1477984657249283,2.129408766263038],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.0011434824669455234,0.0005950523532335207,0.0002870376580295094],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"ac0":{"phys":[0.013879758874512309,0.05752820345280113,0.06140085032139192,0.000741339982559469,0.004427648583161767,0.17845323548636238,0.17845323548636238,-0.12099090150025243,-0.11916585229151969,0.00970586276496973,0.01742340611665634,-0.05603699785929435,0.013807953001315433,-0.01685242187410093,-0.06447480296527718,0.03855565883921119,2.0000600000000173,27.955549298846528,2.954507782844132,3.2102780703146565,2.000060000000017,0,10.638973397272462,0.03285297113850479,2.000060000000017,0.48864006432738377,3.200563155753687,4.9717419448861335,2.177975630378463,4.368491172684372,2.000060000000017,12.000062063489349,4.238319936013834,0.5,0.6923584261598126,1.3695252879152848,29.56625029922179],"ns":[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.6364580244938964,1.6233060123624972,1.617737185125359],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5236811460999047,1.5171968997988172,1.51450020937735],[2.0596075763738098,2.0231892392916953,2.0088823319096267],[1.8982014728262084,1.8830000914874971,1.8765844621361512],[2.202610027694265,2.153999496628614,2.1353391532506225],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.0018976586131793213,0.0005012537966868407,0.0004878194348991624],[0.005899992864181432,0.0006673384415741901,0.0010015014417669946],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"w5arc2":{"phys":[0.010654826763459168,0.05352836477123018,0.05224414983358946,0.00037271631257666197,-0.0003487733727594328,0.1906127858139017,0.1906127858139017,-0.12373472799391239,-0.12147764666782312,0.011592740795620676,0.02518694363124075,-0.05814052439089422,0.015870595429288165,-0.01992487643681092,-0.06619283482882671,0.040557683699931214,2.000059999999959,26.15392832772417,3.2797028639483132,5.885212326164997,2.0000599999993742,0,8.884833983099943,0.02730229314013224,2.000059999999372,0.685451162644105,3.5247516429197887,4.578632014622886,2.5039850700915673,4.4757803156480085,2.0000599999997206,12.000059999999591,3.907550145432537,0.5,0.753020940372843,1.2626438821888506,28.612176032704806],"ns":[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.7046285593993773,1.6889298828564048,1.6825195120103384],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.524353963597312,1.5182289181628896,1.515555817270784],[1.9545220354963173,1.9228589878444673,1.9103334459085144],[1.7037986863708283,1.6956025815002005,1.6920202654880485],[2.1956190769167834,2.1477984657249283,2.129408766263038],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"w5ac1":{"phys":[0.013878902428855882,0.05753195042614345,0.06140436430231381,0.0007398089691820498,0.0044465298364420505,0.17844494522624058,0.17844494522624058,-0.12098343597762926,-0.11915936001886689,0.009713465740585328,0.017423714127095105,-0.056036192344761204,0.013806010992883663,-0.016852444043520685,-0.06447520968643296,0.03855376833544939,2.0000600000000177,27.954978107897485,2.9546772345486407,3.210019023582168,2.0000600000000177,0,10.637234961123152,0.032841767038983505,2.000060000000016,0.489009840407832,3.2003448795230134,4.972938231747185,2.1778782650111586,4.369651765825317,2.000060000000018,12.000061993927487,4.2386160246603986,0.5,0.6923785707622158,1.3696209628277636,29.566553452191133],"ns":[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.6363197868962729,1.623167377078325,1.6175984568562998],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5236878963531195,1.5172032161158149,1.514506383664111],[2.059635647412818,2.0232152155953043,2.0089075400634577],[1.8982014345136333,1.8830000538779588,1.876584424791776],[2.20261002492255,2.1539994943287937,2.1353391511137567],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"w5ac2":{"phys":[0.011314179283659917,0.05454132391078047,0.05611513612292529,0.00010109511243647775,0.0018472875104036555,0.18272479670664166,0.18272479670664166,-0.12802154157105627,-0.12618256355206095,0.021150795739251084,0.031358517797362775,-0.058667998908227555,0.02206556468469145,-0.01773132546465789,-0.06065278473387621,0.04542482218604522,2.000060000006262,27.18973799064789,2.9855822842844333,4.066699740388041,2.000060000006261,0,10.086669697757563,0.01773750500683659,2.000060000006262,1.0881275601726101,4.014214313872165,3.307544540879832,2.6687227873561445,4.0599503542788815,2.000060000006261,12.51400535625554,4.113086555494767,0.5,0.8269134736828391,1.329058715287149,28.973464825379725],"ns":[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.6810380746516866,1.6702273590541128,1.665505556152654],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5240919043481127,1.517427075554117,1.5146211069818398],[1.8318955887111485,1.809057437955401,1.799880659390803],[1.5553930324411744,1.5503250535781874,1.548102804859243],[2.0675719570211113,2.038799874674549,2.027259364112902],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.06294084692577553,0.0040153860770013455,0.002128619827627005],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"w5arc6":{"phys":[0.010971370119553405,0.05481633196076809,0.05772448233800904,0.0005512581905015225,0.005667559206486426,0.18171369591686107,0.18171369591686107,-0.12824934619378267,-0.12661368946230972,0.02191320677758549,0.03130390794381471,-0.05786876382522951,0.02189564113897084,-0.016809428738052024,-0.06065418802734999,0.04623030139793651,2.0000600000087063,27.290735933191588,3.050911889234307,4.099566758626401,2.000061687266327,0,9.669616633452343,0.015134482498486049,2.0000600000087063,1.354622823787823,4.0113666687699,3.3713208559617835,2.593473899706457,3.892578518754115,2.0000600000087063,12.650309848964769,4.143543265519172,0.5,0.8240977921751566,1.3389001702020311,29.092435534415156],"ns":[[1.5290161340589603,1.5233824143514276,1.5208342472242617],[1.6560371021878528,1.6454331374377795,1.6408057041579542],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5249712318958402,1.5182547616005087,1.5154334446697315],[1.8318955887111485,1.809057437955401,1.799880659390803],[1.568707025043843,1.5633623915846873,1.561018737896206],[2.060475377901761,2.0319523712274323,2.0205190935125987],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.12786754315447527,0.1353374793152527,0.13398042432139687],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.06294084692577553,0.0040153860770013455,0.002128619827627005],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]},"w5arc9":{"phys":[0.019890671811447935,0.05773282592950922,0.05849196859887195,0.0019571497828295846,0.008852563360013409,0.1771670880816957,0.1771670880816957,-0.11890609037139378,-0.11697469216884078,0.011426552284125643,0.01826447713405664,-0.05343923277884097,0.013842190781777657,-0.016445961537396105,-0.06175292048673225,0.03815343707110535,2.0001136343110653,26.258983613287242,3.074823295114307,4.285609813666383,2.000060000190296,0,10.25878089664273,0.02028057596938008,2.0000600002221014,0.5212157989239753,3.100810780292778,5.492215076894425,2.1802765606068757,4.534236661767746,2.000060000190297,12.272130687733192,4.308589504398516,0.5,0.7281344753618314,1.3922314432614111,28.587242757933307],"ns":[[1.703798717330792,1.6956024769396851,1.6920201046336865],[1.6479247354442828,1.6338077724826423,1.6279703959229344],[1.52901613405896,1.5233824143514274,1.5208342472242617],[1.5250231619791437,1.5185379356024002,1.5158059054870499],[2.0263073428437948,1.991140595109321,1.9773076941151144],[1.8840234584957354,1.869452547649062,1.8632856400143019],[2.196716278497453,2.1482272381589755,2.1296251057278206],[1.52901613405896,1.5233824143514274,1.5208342472242617]],"al":[[0.0011434824669455234,0.0005950523532335207,0.0002870376580295094],[0.0029927576063970072,0.0006957004725681769,0.0006018118617065267],[0.12786754315447524,0.1353374793152526,0.13398042432139684],[0.0002002003786568117,0.00010004969740753842,0.00020019305900059137],[0.0024867085152215263,0.00047482471371911164,0.00044243198611902104],[0.000400807596840971,0.0004008030606463394,0.00040080737617292683],[0.004061804840265423,0.001670846024202435,0.0020059757120260368],[0.12786754315447524,0.1353374793152526,0.13398042432139684]]}},"basis":[[4,6,0.76],[6,8,0.74],[7,9,0.8],[8,10,0.8],[9,11,0.8]]};
if(process.argv[1]?.endsWith('w5_moment.mjs'))console.log(JSON.stringify(verify(inputs)));

