// Independent doublet model. Native focal length, one shared image
// distance optionally eliminated by a scalar least-squares projection.
const sq=x=>x*x,sum=a=>a.reduce((x,y)=>x+y,0);
function buildD(x,G,s){
 const c=x.slice(0,3).map(v=>v*.01),d=x.slice(3,6).map(v=>v*10),f=100+x[8],t=x[7];
 let st=[],focus=[],p=[],A0;
 for(let k of [1,0,2]){
    let A=1,B=0,C=0,D=1;const n=[1,G[0][k],1,G[1][k],1];
    for(let j=0;j<4;j++){
       if(j===3&&k===1){if(Math.abs(A)<1.e-5)return;A0=A;c[3]=(C+1/f)/((1-n[3])*A)}
       if(j===s||j===0&&s===10)st[k]=[A,B];
       let a=c[j]*(n[j+1]-n[j])
       C-=a*A;D-=a*B;
       if(s===4&&j===1)st[k]=[A+t*d[j]*C,B+t*d[j]*D];
       if(j===3&&s===11)st[k]=[A,B];
       if(j<3){A+=C*d[j]/n[j+1];B+=D*d[j]/n[j+1]}
    }
    if(!st[k]||Math.abs(st[k][0])<1e-6||Math.abs(C)<1e-9)return;
    focus[k]=-A/C;p[k]=-C;
 }
 const a=6.25*Math.abs(st[1][0]);d[3]=focus[1]+x[6]*.1;
 return {c,d,a,st,s,f,t,focus,p,A0}
}
function physicalD(x,G,s,quad,cache=null,fixed=false,fields=[0,1.5,3]){
 const conf=buildD(x,G,s);if(!conf)return;
 const {c,d,a,st,f,t,focus}=conf;
 let r=new Float64Array(4),ax,ay,vx,vy,si,co,colour,g=1e10,aim=0,kk=0,minDisc=1.;
 let seed=[],dist=[],result=[],slopes=[],cells=[],chief=[];
 const inside=s!==0&&s!==10;
 function sag(cur,R){return cur*R*R/(1+Math.sqrt(Math.max(1.e-12,1-cur*cur*R*R)))}
 function ray(x,y,last){
    let u=0,v=si,w=co,n=1,dprev=0;
    for(let j=0;j<4;j++){
       let h=x*x+y*y,S=w-c[j]*(x*u+y*v),delta=S*S-c[j]*c[j]*h;
       if(!(S>0&&delta>0))return false;
       let b=Math.sqrt(delta),L=c[j]*h/(S+b),z=L*w;
       x+=L*u;y+=L*v;
       if(last&&s===j){ax=x;ay=y;return true}
       if(!last){
         r[j]=Math.max(r[j],x*x+y*y);
         if(j)g=Math.min(g,d[j-1]+z-dprev);
         else if(s===10)g=Math.min(g,z);
         if(j===3&&s===11)g=Math.min(g,-z);
         dprev=z;
       }
       let m=j%2?1:G[j>>1][colour],k=n/m,T=1-k*k*(1-delta);
       if(!(T>0))return false;
       if(!last)minDisc=Math.min(minDisc,delta,T);
       let p=Math.sqrt(T)-k*b;
       u=u*k-p*c[j]*x;v=v*k-p*c[j]*y;w=w*k+p*(1-c[j]*z);n=m
       if(!(w>0))return false;
       if(last&&(j===1&&s===4||j===3&&s===11)){
           let l=((j===1?t*d[j]:0.)-z)/w;ax=x+l*u;ay=y+l*v;return true
       }
       const travel=(d[j]-z)/w;
       x+=travel*u;y+=travel*v;
    }
    ax=x;ay=y;vx=u/w;vy=v/w;
    return true;
 }
 let Y=new Float64Array(quad.length*6),U=new Float64Array(Y.length),Rz=0,Vz=0;
 for(let deg of fields){
   const theta=deg*Math.PI/180;si=Math.sin(theta);co=Math.cos(theta);
   let my=0,mv=0,idx=0;
   for(colour=0;colour<3;colour++){
     let [A,B]=st[colour];
     for(let i=0;i<quad.length;i++){
       let q=quad[i],tx=a*q[0],ty=a*q[1];
       let x=tx/A,y=(ty-B*si/co)/A;
       if(!inside){x=tx;y=ty-(s===0?sag(c[0],Math.hypot(tx,ty))*si/co:0)}
       else{
          if(cache){x=cache[kk];y=cache[kk+1]}
          let err=Infinity;
          for(let j=0;j<18;j++){
            if(!ray(x,y,true))return;
            let dx=ax-tx,dy=ay-ty;err=Math.max(Math.abs(dx),Math.abs(dy));
            if(err<3.e-13)break;
            let h=2e-6,X=ax,Y=ay;
            if(!ray(x+h,y,true))return;let a1=(ax-X)/h,c1=(ay-Y)/h;
            if(!ray(x,y+h,true))return;let b1=(ax-X)/h,d1=(ay-Y)/h;
            let D=a1*d1-b1*c1;
            x-=(dx*d1-dy*b1)/D;y-=(dy*a1-dx*c1)/D;
          }
          if(!(err<1e-9))return;
          aim=Math.max(aim,err);
       }
       seed.push(x,y);kk+=2;
       if(!ray(x,y,false))return;
       if(colour===1&&i===0)chief.push([ay,vy,deg?f*Math.tan(theta):0.])
       my+=ay*q[2]/3;mv+=vy*q[2]/3;
       Y[idx]=ax;U[idx++]=vx;Y[idx]=ay;U[idx++]=vy;
     }
   }
   for(let j=0;j<idx;j++){
      let w=1000*Math.sqrt(quad[(j>>1)%quad.length][2]/(3*fields.length));
      let u=w*(Y[j]-(j%2?my:0)),v=w*(U[j]-(j%2?mv:0));
      result.push(u);slopes.push(v);Rz+=u*v;Vz+=v*v;
   }
 }
 const df=fixed?0:-Rz/Vz;d[3]+=df;
 conf.df=df+.1*x[6];
 for(let i=0;i<result.length;i++)result[i]+=df*slopes[i];
 const slack=[];
 for(let [u,v,B]of chief){
    let err=B?(u+v*df)/B-1:0;
    dist.push(err);slack.push((.005-err)*f,(.005+err)*f);
 }
 const reserve=1.e-9;
 slack.push(.1-Math.abs(focus[0]-focus[2]),d[3]-60.,f-99.-reserve,101.-f-reserve)
 const rad=Array.from(r,q=>Math.sqrt(q)*1.001);
 let bl=rad.map((a,i)=>Math.max(rad[i&~1],rad[i|1]));
 for(let j of [0,2]){
    let n=G[j/2][1],V=(n-1)/(G[j/2][0]-G[j/2][2]),other=G[1-j/2];
    let phi=(n-1)*(c[j]-c[j+1]+d[j]*(n-1)/n*c[j]*c[j+1])
    slack.push(d[j]-2.,d[j]+sag(c[j+1],bl[j])-sag(c[j],bl[j])-1.,
        .99999-bl[j]*Math.max(Math.abs(c[j]),Math.abs(c[j+1])),(V>(other[1]-1)/(other[0]-other[2])?1:-1)*phi*f);
 }
 for(let i=0;i<3;i++)for(let j=i+1;j<4;j++)if(j!==i+1||i===1){
    let u=sum(d.slice(i,j)),h=Math.min(bl[i],bl[j]);
    slack.push(u,u+sag(c[j],h)-sag(c[i],h))
 }
 if(s===4)slack.push(t*d[1]-Math.max(0,sag(c[1],Math.min(a,bl[1]))),
       (1-t)*d[1]+Math.min(0,sag(c[2],Math.min(a,bl[2]))),t,1-t);
 if(s===10)slack.push(f*c[0]);if(s===11)slack.push(-f*c[3]);
 slack.push(d[3]-Math.max(0,sag(c[3],bl[3])));
 let raw=0;
 for(let j=0;j<fields.length;j++){
   let v=0;for(let k=0;k<6*quad.length;k++)v+=sq(result[6*quad.length*j+k]);
   cells.push(v);raw+=v
 }
 if(!Number.isFinite(raw+sum(slack)))return;
 return {conf,cells,raw,rms:Math.sqrt(raw),score:raw/400,result,slopes,slack,seed,aim,travel:g,minDisc,dist,rad};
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

 const seeds=[{"z":[0.49203267257923944,4.617630167118605,4.237711155712515,13.964012501102086,0.09820473122046783,4.217158216831132,-0.5995910359921204,0.28878057553843195,0.999997],"slot":10,"ids":["OHARA:BPH5","CDGM:D-ZPK1A-25"],"optics":[[1.6656932811499545,1.6541148492012179,1.6492117046043637],[1.6267586772580824,1.6199897397473384,1.617035457534936]]},{"z":[0.5200895375334729,4.776657583871115,4.385216762382267,13.400637445602138,0.09682302955598873,4.163380661335644,-0.445773292427566,0.28878057553843195,-0.999997],"slot":10,"ids":["OHARA:BPH5","CDGM:D-ZPK1A-25"],"optics":[[1.6656932811499545,1.6541148492012179,1.6492117046043637],[1.6267586772580824,1.6199897397473384,1.617035457534936]]},{"z":[0.5200894957211726,4.776657610366945,4.3925379533246,13.400638877874965,0.0968230312616484,4.138092386808221,-0.719098759127295,0.5,0.9999999999960001],"slot":10,"ids":["SCHOTT:N-KZFS11","SUMITA:K-GFK68"],"optics":[[1.648275440062718,1.637749701171222,1.6332377829456044],[1.598444701900119,1.5923994219218724,1.589780021948662]]}];
// Same physical rays. Undo 1/3 field weight for the per-field budget.
// Zero x centroid follows from reflecting the sampled half disk.
function components(v,Q,beta=1.,gamma=beta){
 let L=Q.length,P=[0,0,0,0,0],lines=[],g=[],deltas=[],proj=0;
 for(let j=0;j<3;j++){
    let Z=0,T=0,A=0,B=0,M=0,lat=0,D=[];
    for(let k=0;k<3;k++){
       let start=(3*j+k)*2*L,a=0,b=0,y=0,t=0,focus=[];
       for(let i=0;i<L;i++){
          let w=Math.sqrt(Q[i][2]);
          y+=v.result[start+2*i+1]*w;t+=v.slopes[start+2*i+1]*w*.001;
       }
       lat+=y*y;
       for(let h=0;h<2;h++){
          let aa=0,bb=0;
          for(let i=0;i<L;i++){
             let w=h?Math.sqrt(Q[i][2]):0,s=start+2*i+h,X=v.result[s]-w*y,U=v.slopes[s]*.001-w*t;
             Z+=X*X;aa+=U*U;bb+=X*U
          }
          T+=bb*bb/aa;a+=aa;b+=bb;focus.push(-bb/aa);
       }
       M+=b*b/a;A+=a;B+=b;
       D.push({start,y,t,focus,shift:b/a,a,b,k})
    }
    
    
// Remove the best possible spectrally affine error. This direction is
// distinct from a pure F-C contrast at fixed d.
    let ta=[1.,tau,0.],at=sum(D.map(({a,k})=>a*ta[k]))/A,lt=(1.+tau)/3.;
    let slope=sum(D.map(({b,k})=>b*(ta[k]-at)))/sum(D.map(({a,k})=>a*sq(ta[k]-at)));
    let spread=sum(D.map(({y,k})=>y*(ta[k]-lt)))/sum(ta.map(v=>sq(v-lt)));

    const wt=Array.isArray(beta)?beta.map(x=>Math.sqrt(x)-1.):[Math.sqrt(beta)-1,Math.sqrt(beta)-1,Math.sqrt(gamma)-1,Math.sqrt(gamma)-1]
    for(let {start,y,t,shift,k} of D){
      for(let i=0;i<2*L;i++){
         let w=i%2?Math.sqrt(Q[i>>1][2]):0,s=start+i;
         let p=(shift-B/A)*(.001*v.slopes[s]-w*t),q=w*y;
         proj+=sq(p+q);
         
         let pf=slope*(ta[k]-at)*(.001*v.slopes[s]-w*t),qf=w*spread*(ta[k]-lt);
         if(beta!==1||gamma!==1)v.result[s]+=wt[0]*pf+wt[1]*(p-pf)+wt[2]*qf+wt[3]*(q-qf);
      }
    }
    let H=B*B/A,z=[Z-T,T-M,M-H,H,lat].map(x=>x*3);
    for(let i=0;i<5;i++)P[i]+=z[i];
    lines.push(z);g.push(D.map(x=>x.focus));deltas.push(D.map(x=>[x.y*3,-x.shift]));
 }
 let G=P[0]+P[1]+P[3],C=P[2]+P[4];
 if(Math.abs(G+C-3*v.raw)>1e-8*(1+v.raw)||Math.abs(3*proj-C)>1e-8*(1+v.raw))throw Error('decomposition');
 v.raw=0;for(let r of v.result)v.raw+=r*r;
 return {G,C,P,lines,g,deltas};
}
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

function fitD(z,G,s,plan,beta=1.,gamma=beta,freeF=false){
 let idx=[0,1,2,3,4,5,...(s===4?[7]:[]),...(freeF?[8]:[])],scale=idx.map(i=>[.14,.45,.48,1.6,.14,.67,.1,.35,.5][i]);
 let x=[0,...idx.map(i=>z[i])],v,hist=[],calls=0;
 function full(x){let y=z.slice();idx.forEach((j,i)=>y[j]=x[i+1]);return y}
 const merit=(val,mu)=>val.raw+mu*mu*sum(val.slack.map(x=>sq(Math.min(0,x))));
 for(let [n,m,mu,it,reg,eps,central]of plan){
    let Q=quadrature(n,m)
    const fn=(x,seed)=>{calls++;let u=physicalD(full(x),G,s,Q,seed);if(u)u.gc=components(u,Q,beta,gamma);return u}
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
 const t=full(x);t[6]=v.conf.df*10;
 return {z:t,hist,calls,score:v.score,GC:[v.gc.G,v.gc.C],slack:Math.min(...v.slack),A:v.conf.A0};
}
function decompose(v,Q){
 let D=components(v,Q),sums=[0,0,0,0],details=[],L=Q.length;
 for(let j=0;j<3;j++){
    let weights=[];
    for(let k=0;k<3;k++){
       let a=0,t=0,p=(j*3+k)*2*L;
       for(let i=0;i<L;i++){
         t+=Math.sqrt(Q[i][2])*v.slopes[p+2*i+1]*.001;
         a+=sq(.001*v.slopes[p+2*i])+sq(.001*v.slopes[p+2*i+1]);
       }
       weights.push((a-t*t)*3.);
    }
    let [F,d,C]=D.deltas[j],a=weights[0],b=weights[1],c=weights[2];
    let axial=tau*F[1]+(1.-tau)*C[1]-d[1],lat=tau*F[0]+(1.-tau)*C[0]-d[0];
    let z=sq(axial)/(sq(tau)/a+1/b+sq(1.-tau)/c),y=sq(lat)/(3*(sq(tau)+1+sq(1.-tau)));
    let u=[D.lines[j][2]-z,z,D.lines[j][4]-y,y];
    if(Math.abs(u[0]+u[1]-D.lines[j][2])+Math.abs(u[2]+u[3]-D.lines[j][4])>1.e-9*(1+D.C))throw Error('split');
    for(let i=0;i<4;i++)sums[i]+=u[i];
    details.push({weights,u,axial,lat});
 }
 return {G:D.G,C:D.C,sums,details};
}
function spectrum(z,glasses,s,Q){
 // lambda is an interpolation coordinate, not the wavelength.
 // The centre material is varied only in a diagnostic calculation.
 // Replace F and C slots in turn to keep the real d-line geometry,
 // its physical stop and the unique sensor frozen.
 let mix=glasses.map(a=>(a[1]-a[2])/(a[0]-a[2]));
 function measure(x,y){
    let H=glasses.map((a,k)=>[(k?y:x)*(a[0]-a[2])+a[2],a[1],a[2]]);
    let b=physicalD(z,H,s,Q,null,true);
    let M=components(b,Q);
    return M.deltas.flatMap(([F,d])=>[F[1]-d[1],F[0]-d[0]]);
 }
 let F=measure(1,1),C=measure(0,0);
 let P=mix.map(r=>{
     let at=measure(r,r);
     let chord=F.map((t,i)=>t*r+(1-r)*C[i]),b=chord.map((t,i)=>t-at[i]);
     return {r,material:at,curve:b,chord};
 });
 return {mix,FminusD:F,CminusD:C,paths:P};
}

let tau=.2974924506336655;

// Conditional obstruction to an exactly affine spectral correction.
// For h=(tau,-1,1-tau), the part orthogonal to span{1,t} has
// energy (h.z)^2/(h^T W^-1 h). Endpoints give a conservative lower
// bound for any tau between two material fractions. This is NOT an
// inequality over altered surfaces or a global branch certificate.
function envelope(z,G,s,n){
 const Q=quadrature(n,2*n),V=physicalD(z,G,s,Q,null,true);
 let D=components(V,Q),a=decompose(V,Q);
 let T=G.map(a=>(a[1]-a[2])/(a[0]-a[2])).sort((u,v)=>u-v);
 let tab=[];
 for(let j=0;j<3;j++){
   let d=D.deltas[j],w=a.details[j].weights;
   for(let c of [1,0]){
      let num=T.map(t=>t*d[0][c]+(1-t)*d[2][c]-d[1][c]);
      let den=T.map(t=>c?sq(t)/w[0]+1/w[1]+sq(1-t)/w[2]:3*(sq(t)+1+sq(1-t)));
      let floor=(num[0]*num[1]<=0?0:Math.min(...num.map(sq)))/Math.max(...den);
      tab.push({j,c,num,den,floor})
   }
 }
 let dl=sum(tab.map(r=>r.floor));
 return {n,score:V.score,G:a.G,C:a.C,interval:T,tab,conditional:dl,conditionalScore:(a.G+dl)/1200}
}
let rows=[];
for(let {z,optics,slot}of seeds)for(let n of [16,32])rows.push(envelope(z,optics,slot,n));

console.log(JSON.stringify(rows));
