let meter=null;
// Small portable optical diagnostic. Adapted from the true-stop ray trace
// in Optiland-WideAngle/w5rest_v8.mjs. All dimensions are mm and radians
// internally. Only the original common sensor enters the merit function.
function front(mask=0,E=49.500001,F=4.07999995,eps=1e-6,fraction=-1){
 const flat=fraction>=0; if(flat&&fraction>1)throw Error("air stop");
 if(![0,1,2,8,9,10,16,17,18].includes(mask))throw Error('mask');
 const omit=k=>k>=0&&k<11&&k%2===1&&(mask&(1<<(k>>1)))!==0;
 const pupil=5-Number(!!(mask&3));
 function bendZ(a){
    return [...a.slice(0,11).filter((x,i)=>!omit(i)).map(y=>y*100),...a.slice(12,24).filter((x,i)=>!omit(i))];
 }
 function physicalZ(z,ns){
    const a=new Float64Array(25);let pos=0;
    for(let i=0;i<11;i++)if(!omit(i))a[i]=.01*z[pos++];
    for(let i=0;i<12;i++)if(!omit(i))a[i+12]=z[pos++];
    let A=1,C=0,n=1;
    for(let k=0;k<12;k++){
       if(omit(k)){a[k]=a[k+1];continue}
       if(k===11)a[k]=(C+1/E)/((1-n)*A);
       if(k===5)a[24]=A*E/(2*F);
       let m=k%2?1:ns[k>>1][1];
       C-=a[k]*(m-n)*A;
       if(flat&&k===5)a[24]=(A+fraction*a[17]*C)*E/(2*F);
       A+=a[k+12]*C/m;n=m;
    }
    return a;
 }
 function mechanics(a,env){
    const {dist,walk,ct,h}=env;
    const b=h.map(v=>Math.sqrt(v)+eps);if(!flat)b[5]=a[24];
    let R=b.map((v,i)=>Math.max(v,b[i^1]));
    for(let k=0;k<10;k+=2)if(omit(k+1))R.fill(Math.max(R[k],R[k+2]),k,k+4);
    const con=[],peak=[];
    function sag(i,r){
       let u=a[i]*r,d=1-u*u;
       if(d<1e-5)peak.push(i);
       return u*r/(1+Math.sqrt(Math.max(d,1e-5)));
    }
    for(let i=0;i<12;i++)if(!omit(i)){
       con.push(.99999+a[i]*R[i],.99999-a[i]*R[i]);
       if(i===11)break;
       let r=Math.min(R[i],R[i+1]);
       con.push(a[i+12]-(i%2?0:2)-eps,a[i+12]+sag(i+1,r)-sag(i,r)-(i%2?0:1)-eps);
    }
    if(flat)con.push(fraction*a[17]-sag(5,Math.min(R[5],a[24])),
                      (1-fraction)*a[17]+sag(6,Math.min(R[6],a[24])));
    con.push(a[23]-10-eps,80-eps-a.slice(12,24).reduce((u,v)=>u+v,0));
    for(let q of dist)con.push((.02-eps-q)*12.,(.02-eps+q)*12.);
    return {con,slack:Math.min(...con),R,b,walk,peak,dist,ct};
 }
function system(a,ns,th,w,env,chiefOnly=false) {
 const c=[],t=[],n=[],plate=[],orig=[],sn=Math.sin(th*Math.PI/180),co=Math.cos(th*Math.PI/180);
 let A=1,B=0,C=0,D=1,U=1,X=0,m=1,a0,b0;
 for(let k=0;k<12;k++) {
   if(omit(k)){if(a[k]!==a[k+1]||a[k+12]!==0)throw Error('missing joint');continue}
   const j=c.length,h=k%2===0?k>>1:-1,g=h<0?1:ns[h][1],p=a[k]*(g-m);
   orig.push(k);c.push(a[k]);t.push(a[12+k]);n.push(h<0?1:ns[h][w]);plate.push(h);
   C-=p*A; D-=p*B;
   if(j===pupil){a0=A;b0=B;if(flat){a0+=fraction*C*t[j];b0+=fraction*D*t[j]}}
   if(j>=pupil){U-=p*X; X+=U*t[j]/g}
   A+=C*t[j]/g;B+=D*t[j]/g;m=g;
 }
 const xp=-X/U,ef=-1/C;
 const shot=new Float64Array(12);const trace=(u,v,r)=>{if(env)env.launched++;
   const dstx=a[24]*u,dsty=a[24]*v;
   let x0=dstx/a0,y0=(dsty-b0*sn/co)/a0;
   for(let rep=0;rep<13;rep++) {
     if(env)env.aimed++;let walk=Infinity,x=x0,y=y0,z=0,i=0,j=sn,k=co,op=sn*y0,one=1;
     let hx=1,hy=0,hz=0,ix=0,iy=0,iz=0,bx=0,by=1,bz=0,ux=0,uy=0,uz=0;
     let ok=true;
     for(let q=0;q<c.length;q++) {
       if(env){if(meter&&meter.hits+env.hits>=meter.max)throw Error("optical budget");env.hits++;}const f=c[q],aa=z-0.5*f*(x*x+y*y+z*z),bb=k-f*(i*x+j*y+k*z);
       const root=Math.sqrt(bb*bb+2*f*aa);
       let L=bb>0?-2*aa/(bb+root):(bb-root)/f;
       x+=L*i;y+=L*j;z+=L*k;op+=one*L;
       if(q>0 && plate[q-1]>=0)r[5+plate[q-1]]=L;
       const nx=-f*x,ny=-f*y,nz=1-f*z,ca=nx*i+ny*j+nz*k,e=one/n[q],ct=Math.sqrt(1-e*e*(1-ca*ca)),g=ct-e*ca;
       const I=e*i+g*nx,J=e*j+g*ny,K=e*k+g*nz;
       if(env)env.ct=Math.min(env.ct,ct);
       if(!(nz>0 && ca>0 && ct>0 && K>0 && (q===0 || (env?L>=-2.:L>=0))))throw Error('bad ray '+[th,w,u,v,q,ca,ct,K,L]);
       if(q<=pupil) {
         hx+=L*ix;hy+=L*iy;hz+=L*iz;
         bx+=L*ux;by+=L*uy;bz+=L*uz;
         const l1=(hx*nx+hy*ny+hz*nz)/ca,l2=(bx*nx+by*ny+bz*nz)/ca;
         hx-=i*l1;hy-=j*l1;hz-=k*l1;bx-=i*l2;by-=j*l2;bz-=k*l2;
         if(q===pupil&&!flat) {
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
         if(q===pupil&&flat){
            // Exact propagation in the S6--S7 air gap to a plane stop.
            // Differentiate both the Snell event and the distance to the plane.
            const u=(fraction*t[q]-z)/K,ex=dstx-x-u*I,ey=dsty-y-u*J;
            if(ex*ex+ey*ey>4e-25){
               const x1=hx+u*ix-I*(hz+u*iz)/K,y1=hy+u*iy-J*(hz+u*iz)/K;
               const x2=bx+u*ux-I*(bz+u*uz)/K,y2=by+u*uy-J*(bz+u*uz)/K;
               const det=x1*y2-x2*y1;
               x0+=(y2*ex-x2*ey)/det;y0+=(x1*ey-y1*ex)/det;
               ok=false;break;
            }
         }
       }
       if(env){
          if(q)walk=Math.min(walk,L);
          let id=orig[q];shot[id]=x*x+y*y;if(omit(id-1))shot[id-1]=shot[id];
       }
       i=I;j=J;k=K;z-=t[q];one=n[q];
     }
     if(!ok)continue;
     if(env){
       for(let f=0;f<12;f++)env.h[f]=Math.max(env.h[f],shot[f]);
       env.walk=Math.min(env.walk,walk);
     }
     const last=-z/k;if(env){env.completed++;env.walk=Math.min(env.walk,last)}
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
function env0(){return {h:new Array(12).fill(0),dist:[],ct:1.,walk:100.,launched:0,aimed:0,hits:0,completed:0}}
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

const fields=[0,7,10,12,14];
function measure(S,opts,stats){
 let {n=3,m=6,full=false,kind='true',edge=0}=opts,q=gauss(n);
 if(edge)q=[...q.map(([u,p])=>[u,p*(1-edge)]),[1,edge]];
 let area=[];
 for(let [u,p] of q)for(let j=0;j<m+Number(!!edge);j++){
   let g=Math.PI*(j+(edge?0:.5))/m,rr=Math.sqrt(u);
   area.push([Math.sin(g)*rr,Math.cos(g)*rr,p/(3*m)*(edge&&(j===0||j===m)?.5:1)]);
 }
 return z=>{
   let a=opts.hold?S.phys:physicalZ(z,S.ns),env=env0(),r=[],rms=[],field=[];
   stats.calls++;
   try{
     for(let th of fields){
       let rays=[],mean=0;
       for(let w=0;w<3;w++){
         let Q=system(a,S.ns,th,w,env);
         let meanW=0,u=[];
         for(let [x,y,p] of area){
           let t=Q.ray(x,y);
           mean+=t[1]*p;meanW+=3*t[1]*p;
           u.push([t[0],t[1],Math.sqrt(p*.2)*1e3]);
         }
         rays.push([u,meanW]);
       }
       let loss=0;
       for(let [u,mw] of rays){
         for(let [x,y,p]of u){
           y-=(kind==='local'?mw:mean);
           r.push(p*x,p*y);loss+=p*p*(x*x+y*y);
         }
       }
       rms.push(Math.sqrt(5*loss));
       field.push(mean);
     }
     if(full)for(let th=0;th<=14;th++)for(let w=0;w<3;w++){
        let Q=system(a,S.ns,th,w,env);
        for(let j=1;j<128;j++){
           let phi=Math.PI*j/128;
           Q.ray(.999999*Math.sin(phi),.999999*Math.cos(phi));
        }
     }
     let loss=dot(r,r),um=Math.sqrt(loss);
     return {...mechanics(a,env),loss,r,score:loss/625,rms,um,field};
   }catch(e){stats.failed++;stats.err=String(e);return null}
   finally {if(meter)meter.hits+=env.hits;for(let k of ['launched','hits','completed','aimed'])stats[k]+=env[k]}
 };
}
return {chol,triangular,dualstep,dot,measure,bendZ,physicalZ,env0,system,mechanics,correct,gauss};
}
function book(){return {calls:0,failed:0,launched:0,completed:0,hits:0,aimed:0}}
function brief(p){
 if(!p)return null;
 let {score,um,loss,rms,slack,walk,peak,dist,R,b,ct,con}=p;
 return {score,um,loss,rms,slack,walk,peak,ct,dist:[Math.min(...dist),Math.max(...dist)],tight:con.map((x,i)=>[i,x]).filter(([i,x])=>x<1e-5),radii:R.filter((q,i)=>i%2===0),b};
}
function probe(S,n=16,m=32,full=true,ref=false,eps=1e-6){
 const T=ref?front(S.mask,S.efl,S.fno,1.e-9,S.fraction):front(S.mask,undefined,undefined,eps,S.fraction);
 let ledger=book(),z=T.bendZ(S.phys),r=T.measure(S,{n,m,full},ledger)(z);
 return {ledger,p:brief(r)};
}
function run(S,stage,keep=false){
 const T=front(S.mask,undefined,undefined,undefined,S.fraction),ledger=book(),z=T.bendZ(S.phys);
 let fn=T.measure(S,stage,ledger);
 let out=T.correct(fn,z,stage.steps,stage.ls??1e-3,stage.limit??.4,stage.age??1);
 if(!out)return {stage,ledger,S,ok:false};
 let [y,p]=keep&&out.best?out.best:[out.z,out.r];
 return {stage,ledger,S:{...S,phys:Array.from(T.physicalZ(y,S.ns)),efl:49.500001,fno:4.07999995},ok:true,
         raw:brief(out.raw),result:brief(p),last:brief(out.r),best:brief(out.best?.[1]),
         checks:out.checks,path:out.path};
}

const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function random(seed){
 let n=seed>>>0;
 return function(){
   n=(Math.imul(n,1664525)+1013904223)>>>0;
   return n*2.3283064365386963e-10;
 };
}
function hazard(old,newCost,T=.045){
 const mu=.25/(.16*9.99*9.9);
 const val=Math.exp(clamp((newCost-old)/T,-50,50))-1+5*T*mu*Math.exp(Math.min(50,newCost/T));
 return val>0?val/(1+val):0;
}
function spectrum(n){
 const [f,d,c]=n;
 return [20/d,100*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1)];
}
function closest(S,C){
 let items=Object.entries(C).map(([k,n])=>[k,n,spectrum(n)]);
 return S.ns.map(n=>{
   let s=spectrum(n);
   return items.map(([k,v,t])=>[k,v,Math.hypot(...s.map((x,j)=>x-t[j]))]).sort((a,b)=>a[2]-b[2]);
 });
}
function matrix(S,i=0,j=11,w=1){
 let A=1,B=0,C=0,D=1,h,tot=0,pz=0;
 for(let k=i;k<=j;k++){
    let n=S.ns[k>>1][w],p=S.phys[k]*(n-1)*(1-2*(k%2));
    C-=p*A;D-=p*B;pz+=p/n;
    if(k===5)h=A;
    if(k<j){let u=S.phys[12+k]/(k%2?1:n);A+=u*C;B+=u*D;tot+=S.phys[12+k]}
 }
 return {A,B,C,D,h,tot,pz};
}
// Rebuild a selected physical doublet by matching both its d-line matrix
// and its d-line Petzval sum. t1,t2,g remain exactly at their source values.
// B is invariant, so the two central powers satisfy a bilinear equation.
// Eliminating q makes the Petzval equation quadratic in p.
function abcd(S,Q,j,match=true){
 let i=j*2,a=Q.phys,n=Q.ns[j][1],m=Q.ns[j+1][1],u=a[12+i]/n,g=a[13+i],v=a[14+i]/m;
 let {A,B,C,D,pz}=matrix(S,i,i+3);
 let d0=v*(g+u),d1=-v*g*u,q0=u+v+g-B,q1=-u*(g+v);
 let p0=a[i+1]*(1-n);
 let U=(1-A)/(B*n)+(1-D)/(B*m)-pz;
 let P=(1-(g+v)/B)/n-u/(B*m);
 let Q0=(1-(g+u)/B)/m-v/(B*n);
 let H=(g*v/n+u*g/m)/B;
 let c0=U*d0+Q0*q0,c1=U*d1+P*d0+Q0*q1+H*q0,c2=P*d1+H*q1;
 let disc=c1*c1-4*c2*c0;
 let powers=[p0];
 if(match&&disc>=0){
    let t=-.5*(c1+Math.sign(c1)*Math.sqrt(disc));
    powers=[t/c2,c0/t];
 }
 return powers.map(p=>{
   let q=(q0+q1*p)/(d0+d1*p),A0=1-(g+v)*p-v*q+g*v*p*q;
   let D0=1-u*p-(g+u)*q+u*g*p*q;
   let x=a.slice();x[i]=(A0-A)/(B*(n-1));x[i+1]=p/(1-n);
   x[i+2]=q/(m-1);x[i+3]=(D0-D)/(B*(1-m));
   return {...Q,phys:x,root:match&&disc>=0};
 });
}
// Alternative transformation that preserves all d-line interface powers
// and every propagation matrix, leaving longitudinal colour free.
function transfer(S,Q){
 let a=Q.phys.slice();
 for(let i=0;i<6;i++){
    let m=Q.ns[i][1],n=S.ns[i][1];
    a[2*i]*=(n-1)/(m-1);a[2*i+1]*=(n-1)/(m-1);a[12+2*i]*=m/n;
 }
 return {...Q,phys:a};
}
function draw(S,C,seed,num,mode){
 let rng=random(seed),N=closest(S,C),rows=[];
 for(let i=0;i<num;i++){
    let j=([0,1,3,4])[Math.floor(rng()*4)],Q={...S,glass:S.glass.slice(),ns:S.ns.slice()};
    let t=rng();
    for(let b=0;b<2;b++){
       let k=j+b,p=rng();
       if(b===0&&t<.33||b===1&&t>.67)continue;
       let ix=Math.floor(Math.pow(N[k].length,Math.pow(p,2.2)));
       [Q.glass[k],Q.ns[k]]=N[k][ix];
    }
    let delta=Math.max(...Q.ns.flatMap((n,k)=>n.map((v,w)=>Math.abs(v-S.ns[k][w]))));
    rows.push({j,Q,delta,i});
 }
 return rows;
}
function profile(S,T,stats,opts){
 const z=T.bendZ(S.phys),fn=T.measure(S,opts,stats),base=fn(z);
 let J=[],A=base.con.map(()=>new Float64Array(z.length));
 for(let k=0;k<z.length;k++){
    let x=z.slice(),h=1e-5;x[k]+=h;let r=fn(x);
    J.push(Float64Array.from(r.r,(v,i)=>(v-base.r[i])/h));
    for(let j=0;j<A.length;j++)A[j][k]=(r.con[j]-base.con[j])/h;
 }
 let H=J.map(a=>J.map(b=>T.dot(a,b)));
 stats.checks++;
 return (Q,p)=>{
   let b=J.map(a=>-T.dot(a,p.r)),ans=T.dualstep(H,b,p.con,A,1e-4);
   if(!ans||ans.it>90)return null;
   let scale=1/Math.max(1,...Array.from(ans.d,x=>Math.abs(x)/.75));
   let y=T.bendZ(Q.phys).map((u,i)=>u+scale*ans.d[i]);
   return {...Q,phys:Array.from(T.physicalZ(y,Q.ns))};
 };
}
function criterion(p,S,frozen){
 if(!p)return Infinity;
 let loss=p.loss+36*p.con.reduce((x,u)=>x+Math.min(0,u)**2,0);
 if(frozen){
    let {C,h}=matrix(S),E=-1/C,F=E*h/(2*S.phys[24]);
    loss+=36*(Math.max(0,Math.abs(E-50)-.5)**2+Math.max(0,Math.abs(F-4)-.08)**2);
    for(let k=0;k<12;k++)if(k!==5)loss+=36*Math.max(0,p.b[k]-S.clear[k])**2;
 }
 return loss;
}
function trial(data,key,seed,mode,num,steps=8,seconds=5,maxHits=0){
 if(maxHits)meter={max:maxHits,hits:0};
 const date=Date.now(),T=front(),S=data.anchors[key];
 const stats={...book(),checks:0,generated:0,solves:0,rejected:0,admissible:0};
 const frozen=mode==='frozen',adjust=['profile','petz'].includes(mode);
 const opts={n:3,m:6,hold:frozen},fix=adjust?profile(S,T,stats,opts):null;
 let rows=draw(S,data.cat,seed,num,mode),ranked=[],seen=new Set();
 let cost=0,accepts=0,hazards=0,rerolls=0,grow=1;
 const tick=()=>.001*(Date.now()-date);
 for(let {j,Q,delta,i}of rows){
    if(meter?meter.hits>.27*meter.max:tick()>.45*seconds)break;
    stats.generated++;
    let id=Q.glass.join('|');
    if(seen.has(id)||delta<2e-5){stats.rejected++;continue}
    seen.add(id);
    let candidates=frozen?[Q]:(mode==='petz'?abcd(S,Q,j):[transfer(S,Q)]);
    if(mode==='petz')stats.solves++;
    for(let B of candidates){
       let z=T.bendZ(B.phys);
       if(Math.max(...z.map(Math.abs))>38){stats.rejected++;continue}
       let p=T.measure(B,opts,stats)(z);
       if(!p){stats.rejected++;continue}
       if(adjust){
          let Y=fix(B,p);
          if(!Y){stats.rejected++;continue}
          B=Y;p=T.measure(B,opts,stats)(T.bendZ(B.phys));
          if(!p){stats.rejected++;continue}
       }
       let val=criterion(p,B,frozen);
       if(p.slack>=-1.e-7)stats.admissible++;
       ranked.push({S:B,cost:val,i,j,delta});
    }
 }
 ranked.sort((u,v)=>u.cost-v.cost);
 let accepted=[],log=[],rng=random((seed+71099)>>>0);
 let cursor=0,current=null;
 while((meter?meter.hits<.46*meter.max:tick()<seconds)&&log.length<Math.min(6,ranked.length*2)){
   if(!current){
      if(cursor>=ranked.length)break;
      current=ranked[cursor++];rerolls++;
   }
   let b=run(current.S,{n:3,m:6,steps,ls:.001,limit:.3});
   for(let k of ['calls','failed','launched','completed','hits','aimed'])stats[k]+=b.ledger[k];
   stats.checks+=b.checks||0;
   let val=b.ok?criterion(b.result?.con?b.result:{...b.result,con:b.result.tight.map(v=>v[1])},b.S,false):Infinity;
   let prob=hazard(current.cost,val),restart=frozen||!b.ok||rng()<prob;
   if(!frozen)hazards++;
   log.push({i:current.i,j:current.j,raw:current.cost,delta:current.delta,after:val,score:b.result?.score,margin:b.result?.slack,checks:b.checks,prob,restart});
   if(b.ok){
      if(!restart)accepts++;
      accepted.push({S:b.S,cost:val,i:current.i,j:current.j,delta:current.delta});
   }
   current=restart?null:accepted[accepted.length-1];
 }
 accepted.sort((u,v)=>u.cost-v.cost);
 let best=accepted[0],result;
 if(best&&(meter?meter.hits<.85*meter.max:tick()<seconds)){
   let b=run(best.S,{n:4,m:8,steps:10,ls:1e-4,limit:.28},true);
   for(let k of ['calls','failed','launched','completed','hits','aimed'])stats[k]+=b.ledger[k];
   stats.checks+=b.checks||0;
   let verify=probe(b.S);
   for(let k of ['calls','failed','launched','completed','hits','aimed'])stats[k]+=verify.ledger[k];
   result={id:best.i,S:b.S,verify:verify.p};
 }
 let optics=meter;meter=null;
 return {key,seed,mode,num,steps,seconds,optics,elapsed:tick(),stats,n:ranked.length,accepts,hazards,rerolls,log,result};
}

function glue(S,mask,preserve=true){
 let Q={...S,phys:S.phys.slice(),mask};
 for(let j of [0,1,3,4])if(mask&(1<<j)){
    let k=2*j,a=Q.phys,n=Q.ns[j][1],m=Q.ns[j+1][1],{A,B,D,tot}=matrix(Q,k,k+3);
    let x=a[k+12]+.5*a[k+13],y=tot-x;
    let u=x/n,v=y/m,P=(u+v-B)/(u*v);
    if(preserve){
       a[k]=(1-v*P-A)/(B*(n-1));
       a[k+1]=a[k+2]=P/(m-n);
       a[k+3]=(1-u*P-D)/(B*(1-m));
    }else a[k+1]=a[k+2]=.5*(a[k+1]+a[k+2]);
    a[k+12]=x;a[k+13]=0;a[k+14]=y;
 }
 return Q;
}

// A raw-index hull. The affine coordinates below precondition the three
// measured refractive indices. They do not change convex combinations.
function spectralX([f,d,c]){return [10*(d-1.65),100*(f-c-.020*(d-1)),1500*(.3*f-d+.7*c)]}
function spectralN([u,v,w]){
 let d=1.65+.1*u,h=.01*v+.020*(d-1),s=w/1500;
 return [d+s+.7*h,d,d+s-.3*h];
}
function faces(C){
 let pts=Object.values(C).map(spectralX),idx=pts.map((_,i)=>i);
 const sub=(a,b)=>a.map((u,i)=>u-b[i]),cross=([x,y,z],[u,v,w])=>[y*w-z*v,z*u-x*w,x*v-y*u],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const norm=x=>Math.sqrt(dot(x,x));
 const atMax=f=>idx.reduce((i,j)=>f(pts[i])>f(pts[j])?i:j,0);
 let a=atMax(r=>-r[0]),b=atMax(r=>r[0]),axis=sub(pts[b],pts[a]);
 let c=atMax(r=>norm(cross(sub(r,pts[a]),axis))),n=cross(sub(pts[c],pts[a]),axis);
 let d=atMax(r=>Math.abs(dot(n,sub(r,pts[a])))),base=[a,b,c,d];
 let inner=pts[a].map((_,i)=>base.reduce((s,k)=>s+.25*pts[k][i],0));
 const triangle=(i,j,k)=>{
   let y=cross(sub(pts[j],pts[i]),sub(pts[k],pts[i]));
   let l=norm(y);if(!(l>1e-14))return null;
   if(dot(y,sub(inner,pts[i]))>0){[i,j]=[j,i];l=-l}
   let g=y.map(t=>t/l),h=dot(g,pts[k]);return {i,j,k,g,h};
 };
 const dist=(r,p)=>dot(r.g,p)-r.h;
 let facets=base.map(v=>triangle(...base.filter(x=>v!==x)));
 for(let k of idx){
    if(base.includes(k))continue;
    let active=facets.filter(r=>dist(r,pts[k])>1e-11);
    if(!active.length)continue;
    facets=facets.filter(r=>dist(r,pts[k])<=1e-11);
    let edges=new Map();
    for(let r of active)for(let [i,j]of [[r.i,r.j],[r.j,r.k],[r.k,r.i]]){
       let key=i+','+j,opposite=j+','+i;
       if(edges.has(opposite))edges.delete(opposite);else edges.set(key,[i,j]);
    }
    for(let [i,j]of edges.values()){
       let f=triangle(i,j,k);if(f)facets.push(f);
    }
 }
 let maxOutside=Math.max(...facets.map(r=>Math.max(...pts.map(p=>dist(r,p)))));
 if(maxOutside>2.e-10)throw Error('hull orientation '+maxOutside);
 return {facets,maxOutside,vertices:new Set(facets.flatMap(u=>[u.i,u.j,u.k])).size};
}
function hullFit(S,C,stage={},keep=false){
 let {facets}=faces(C),T=front(S.mask),ledger=book(),s=T.bendZ(S.phys);
 let base=stage.reference||S.ns;
 let free=stage.free||[0,1,2,3,4,5],z=[...s,...free.flatMap(k=>spectralX(S.ns[k]))];
 // The last refracting power and physical stop are always solved anew.
 // Every other d-line power and reduced thickness defines a smooth chart.
 function convert(x){
    let y=T.physicalZ(x.slice(0,s.length),base);
    let ns=S.ns.map(a=>a.slice()),coords=[];
    for(let j=0;j<free.length;j++){
       let i=free[j],u=x.slice(s.length+3*j,s.length+3*j+3);
       ns[i]=spectralN(u);coords.push(u);
    }
    let n=1,n0=1;
    for(let k=0;k<12;k++){
       if((k%2)&&((S.mask||0)&(1<<(k>>1))))continue;
       let m=k%2?1:ns[k>>1][1],m0=k%2?1:base[k>>1][1];
       if(Math.abs(m-n)<1e-5)return null;
       y[k]*=(m0-n0)/(m-n);
       y[k+12]*=m/m0;n=m;n0=m0;
    }
    let b=T.bendZ(Array.from(y));
    return {ns,coords,b};
 }
 function fn(x){
    let u=convert(x);
    if(!u)return null;
    let p=T.measure({...S,ns:u.ns},stage,ledger)(u.b);
    if(!p)return null;
    for(let a of u.coords)for(let f of facets){
       let g=f.g;
       p.con.push(f.h-a[0]*g[0]-a[1]*g[1]-a[2]*g[2]);
    }
    p.slack=Math.min(p.slack,...p.con);
    return p;
 }
 let out=T.correct(fn,z,stage.steps??25,stage.ls??.005,stage.limit??.24,stage.age??4);
 if(!out)return {ledger,stage,S,ok:false};
 let [x,p]=keep&&out.best?out.best:[out.z,out.r],u=convert(x);
 let physical=Array.from(T.physicalZ(u.b,u.ns));
 let glass=S.glass.slice();for(let i of free)glass[i]=null;
 return {stage,ledger,S:{...S,phys:physical,ns:u.ns,glass,efl:49.500001,fno:4.07999995,continuous:true},
         ok:true,raw:brief(out.raw),result:brief(p),last:brief(out.r),best:brief(out.best?.[1]),checks:out.checks,path:out.path};
}

function powerStep(T,S,z,ns){
 let y=T.physicalZ(z,S.ns),n=1,n0=1;
 for(let k=0;k<12;k++){
    if(k%2&&(S.mask&(1<<(k>>1))))continue;
    let m=k%2?1:ns[k>>1][1],m0=k%2?1:S.ns[k>>1][1];
    y[k]*=(m0-n0)/(m-n);
    y[k+12]*=m/m0;n=m;n0=m0;
 }
 let b=T.bendZ(Array.from(y));
 return {...S,ns,phys:Array.from(T.physicalZ(b,ns))};
}
function regmap(S,opts={}){
 let t0=Date.now(),T=front(S.mask,undefined,undefined,undefined,S.fraction),ledger=book(),z=T.bendZ(S.phys),n=z.length;
 let f=T.measure(S,opts,ledger),p=f(z),m=p.r.length,q=p.con.length;
 let indices=opts.indices||[0,1,2,3,4,5],v=indices.length*3,dim=n+v;
 let J=[],A=p.con.map(()=>new Float64Array(dim));
 const active=opts.active||p.con.map((a,i)=>[a,i]).filter(([a,i])=>a<(opts.activeLimit??1e-5)).map(x=>x[1]);
 for(let j=0;j<dim;j++){
   let h=j<n?6.e-6:8.e-6,R=[];
   for(let d of [h,-h]){
      if(j<n){let x=z.slice();x[j]+=d;R.push(f(x))}
      else{
         let ns=S.ns.map(u=>u.slice()),piece=indices[Math.floor((j-n)/3)];
         let w=spectralX(ns[piece]);w[(j-n)%3]+=d;ns[piece]=spectralN(w);
         let Q=powerStep(T,S,z,ns);
         R.push(T.measure(Q,opts,ledger)(T.bendZ(Q.phys)));
      }
   }
   if(!R[0]||!R[1])throw Error('derivative '+j+' '+ledger.err);
   J.push(Float64Array.from(R[0].r,(x,k)=>(x-R[1].r[k])/(2*h)));
   for(let i=0;i<q;i++)A[i][j]=(R[0].con[i]-R[1].con[i])/(2*h);
 }
 let rho=opts.ridge??1.e-5,mu=opts.nr??1.e-6;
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
 const beta=opts.beta??0;
 let w0=Array.from(p.r,u=>u*(1-beta)),g0=Array(n).fill(0),margin0=p.con.map(()=>0);
 if(beta!==1||active.length){
    let x=T.triangular(L,J.slice(0,n).map(a=>-T.dot(a,w0)));
    let y=U.map((b,i)=>-T.dot(b,x)-p.con[active[i]]/scale[i]);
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

function regpair(S,C,M,opts={}){
 const date=Date.now(),K=M.indices,v=3*K.length,T=front(S.mask),R=M.R;

 const sizes=opts.sizes||[28,24,24,28,22,26],keep=opts.keep??24;
 const A=S.ns.map(spectralX);
 let lists=K.map((k,i)=>{
    let items=Object.entries(C).map(([id,n])=>{
       let h=spectralX(n),d=h.map((v,j)=>v-A[k][j]);
       let e=Array.from({length:v},(_,b)=>d[0]*R[3*i][b]+d[1]*R[3*i+1][b]+d[2]*R[3*i+2][b]);
       let score=d.reduce((s,x,j)=>s+x*x*(opts.weight?.[j]||1),0);
       if(opts.prior)score+=opts.prior*T.dot(e,e);
       return {id,d,e,score,h,n};
    });
    items.sort((a,b)=>a.score-b.score);
    let seen=[],result=[];
    for(let item of items){
       if(seen.some(q=>Math.max(...item.n.map((x,j)=>Math.abs(q[j]-x)))<(opts.distinct??2.e-5)))continue;
       seen.push(item.n);result.push(item);
       if(result.length>=sizes[i])break;
    }
    if(opts.origin){
       let n=opts.origin.ns[k],j=items.findIndex(x=>n.every((u,i)=>u===x.n[i]));
       if(j<0)throw Error('origin');
       if(!result.includes(items[j]))result[result.length-1]=items[j];
    }
    return result;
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
 for(let a of lists[0])for(let b of lists[1])for(let g of lists[2])pts.push({a,b,g,e:a.e.map((u,i)=>u+b.e[i]+g.e[i])});
 let index=tree(pts),worst=Infinity,rows=[],visits=0,leaves=0,queries=0,updates=0;
 for(let c of lists[3])for(let d of lists[4])for(let e of lists[5]){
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
             let seq=[p.a,p.b,p.g,c,d,e],ids=seq.map(x=>x.id),delta=seq.flatMap(x=>x.d);
             if(opts.origin&&opts.changes){
                let changes=seq.filter((x,i)=>x.n.some((u,j)=>Math.abs(u-opts.origin.ns[i][j])>2.e-5)).length;
                if(changes<opts.changes)continue;
             }
             let norm=0,fee=opts.fee??10;
             for(let j=0;j<M.p.con.length&&y+fee*norm<worst;j++){
                let v=M.p.con[j]+M.margin0[j];
                for(let k=0;k<delta.length;k++)v+=delta[k]*M.sensitivity[k][j];
                if(v<0)norm+=v*v;
             }
             let violation=Math.sqrt(norm),score=y+fee*norm;
             if(!(score<worst))continue;
             let dz=M.z.map((_,j)=>(M.g0?.[j]||0)+delta.reduce((s,u,k)=>s+u*M.dz[k][j],0));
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

function regseed(S,C,M,row,t=1,project=true){
 let T=front(S.mask,undefined,undefined,undefined,S.fraction);
 let x=M.z.map((v,j)=>v+(project?t*row.dz[j]:0));
 let ns=row.ids.map((id,i)=>t===1?C[id]:C[id].map((v,j)=>S.ns[i][j]+t*(v-S.ns[i][j])));
 let Q=powerStep(T,S,x,ns);
 return {...Q,glass:row.ids,continuous:t!==1,efl:49.500001,fno:4.07999995};
}

export {front,run,probe,book,brief,trial,draw,matrix,abcd,transfer,profile,criterion,glue,spectralX,spectralN,faces,hullFit,powerStep,regmap,regpair,regseed};
