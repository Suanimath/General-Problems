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
// The reported Seidel S_j are lengths in mm. Under a change of
// field tangent, coma scales linearly and astigmatism quadratically.
function seidel(c,l,theta=14){
 let {S,stop,optic}=c,N=optic.map(t=>[t[l],t[l],t[l]]);
 const {ap:[a,b]}=system(S,N),tau=Math.tan(theta*Math.PI/180);
 let h=stop/a,z=-b/a*tau,u=0,v=tau,n=1,H=h*v;
 let rows=[];
 for(let i=0;i<12;i++){
   let m=i%2?1:optic[i>>1][l],k=1/S[i][0],p=k*(m-n),d=S[i][1];
   let s=n*(h*k+u),q=n*(z*k+v);
   let U=(n*u-p*h)/m,V=(n*v-p*z)/m,W=h*(u/n-U/m);
   const ss=[W*s*s,W*s*q,W*q*q,H*H*k*(1/n-1/m)];
   rows.push({h,z,s,q,ss,p});
   h+=U*d;z+=V*d;u=U;v=V;n=m;
 }
 let w=[0,1,2,3].map(j=>sum(rows.map(t=>t.ss[j])));
 return {rows,w,small:1000*w[2]/(u*u)};
}
function bestShift(c,theta,n,m,scale){
 let Q=quadrature(n,m).map(([x,y,w])=>[scale*x,scale*y,w]);
 let nu=Q.length,ap=system(c.S,c.optic),o=physical({...c,ap:ap.ap,f:-1/ap.C},c.optic,Q,[theta]);
 return [0,1,2].map(t=>{
   let du=[0,1].map(j=>{
    let r=Q.map((q,i)=>o.result[2*(t*nu+i)+j]);
    let s=Q.map((q,i)=>o.slopes[2*(t*nu+i)+j]*Math.sqrt(q[2]/3));
    let a=sum(s.map(sq)),b=sum(s.map((u,i)=>u*r[i]));
    if(j){
     let dx=sum(Q.map((q,i)=>r[i]*Math.sqrt(q[2]))),dv=sum(Q.map((q,i)=>s[i]*Math.sqrt(q[2])));
     a-=dv*dv;b-=dv*dx;
    }
    return -b/a;
   })
   return {du,separation:du[0]-du[1]}
 })
}
function inspect(c){
 let v=[0,1,2].map(t=>seidel(c,t)),third=v.map(t=>t.small);
 let test=([t,p,n,m])=>{
    let image=bestShift(c,t,n,m,p),sep=image.map(h=>h.separation*(Math.tan(14*Math.PI/180)/Math.tan(t*Math.PI/180))**2);
    return {theta:t,p,n,m,sep,delta:sep[0]-sep[2],du:image.map(x=>x.du)};
 };
 let sweep=[[.2,.03,3,8],[.5,.1,4,12],[7,1,5,12],[14,.05,4,12],[14,.5,5,14],[14,1,8,20]].map(test);
 return {score:c.score,S:v.map(t=>t.w),third,thirdFC:third[0]-third[2],sweep};
}// Exact meridional chief ray + two collimated Jacobi fields. Parameterized by
// input height in the vertex plane; aiming only selects the central ray.
function pencil(lens,lambda,theta){
 const {S,optic}=lens;
 const t=theta*Math.PI/180;
 function march(y,full){
  let u=0,v=Math.sin(t),w=Math.cos(t),n=1;
  let sx=1,sl=0,ty=1,tv=0,tw=0;
  let ws=0,segments=[],slopes;
  for(let k=0;k<12;k++){
    let c=1/S[k][0],L=S[k][1],m=k%2?1:optic[k>>1][lambda],e=n/m;
    let a=w-c*y*v,ci=Math.sqrt(a*a-c*c*y*y),tau=c*y*y/(a+ci);
    let Y=y+tau*v,Z=tau*w,ny=-c*Y,nz=1-c*Z;
    let dt=-(ny*(ty+tau*tv)+nz*tau*tw)/ci;
    let dY=ty+tau*tv+v*dt,dZ=tau*tw+w*dt;
    if(!full&&k===5)return [Y,dY];
    let ct=Math.sqrt(1-e*e*(1-ci*ci)),beta=ct-e*ci;
    let dci=ny*tv+nz*tw-c*(dY*v+dZ*w),dbeta=(e*e*ci/ct-e)*dci;
    let V=e*v+beta*ny,W=e*w+beta*nz;
    let dV=e*tv+dbeta*ny-beta*c*dY,dW=e*tw+dbeta*nz-beta*c*dZ;
    let p=V/W,dp=(dV-p*dW)/W;
    let X=sx+tau*sl,dU=e*sl-beta*c*X,ds=dU/W;
    let h=L-Z;
    sx=X+h*ds;ty=dY-p*dZ+h*dp;
    let wn=ty*ds-sx*dp;
    segments.push({k,Y,Z,ci,ct,p,X,dY,dp,ds,ws:wn,delta:wn-ws});
    ws=wn;
    sl=dU;y=Y+h*p;v=V;w=W;tv=dV;tw=dW;n=m;
    slopes=[ds,dp];
  }
  let denom=slopes[0]*slopes[1];
  let zS=-sx/slopes[0]*1000,zT=-ty/slopes[1]*1000;
  let scale=1000/denom;
  let contributions=segments.map(b=>b.delta*scale);
  if(Math.abs(sum(contributions)-(zS-zT))>5e-8)throw Error('non-telescoping');
  return {zS,zT,A:zS-zT,denom,contributions,meridional:y,segments}
 }
 let [a,b]=system(S,optic.map(v=>[v[lambda],v[lambda],v[lambda]])).ap;
 let y=-(b/a)*Math.tan(t);
 for(let i=0;i<12;i++){
  let [v,g]=march(y,false);
  if(Math.abs(v)<1.e-13)break;
  y-=v/g;
 }
 let error=Math.abs(march(y,false)[0]);if(!(error<1e-11))throw Error('no aim');
 return {...march(y,true),y,error}
}
function red(c,angle){
 let p=[0,1,2].map(t=>pencil(c,t,angle));
 let contrast=p[0].contributions.map((z,i)=>z-p[2].contributions[i]);
 let delta=p[0].A-p[2].A;
 return {angle,sep:p.map(t=>t.A),delta,contrast,axis:p.map(t=>[t.zS,t.zT])}
}
function zeros(f,dx=.5){
 let result=[],a=dx,b=f(a);
 for(let i=dx*2;i<=14;i+=dx){
   let z=f(i);
   if(b*z<0){
    let lo=a,hi=i;
    for(let j=0;j<32;j++){
      let mid=(lo+hi)/2;
      if(b*f(mid)>0)lo=mid;else hi=mid;
    }
    result.push((lo+hi)/2);
   }
   b=z;a=i;
 }
 return result;
}function analyze(c) {
 let edge=Math.tan(14*Math.PI/180);
 let at=[.05,.1,.25,4,7,8,9,10,11,12,13,14].map(t=>red(c,t));
 let para=[0,1,2].map(l=>seidel(c,l).small);
 let roots=zeros(t=>red(c,t).delta);
 let near=at.slice(0,2).map(d=>d.contrast.map(z=>z*sq(edge/Math.tan(d.angle*Math.PI/180))));
 let limit=near[0].map((z,k)=>(4*z-near[1][k])/3);
 if(Math.abs(sum(limit)-para[0]+para[2])>1.e-4)throw Error('small field');
 let residual=at.at(-1).contrast.map((z,k)=>z-limit[k]);
 let small=bestShift(c,14,3,12,.01).map(t=>t.separation);
 let finite=bestShift(c,14,12,32,1).map(t=>t.separation);
 return {para,at,limit,residual,small,finite,roots,wavelengths:[0,1,2].map(l=>zeros(t=>pencil(c,l,t).A))};
}
const designs={"f4c":{"S":[[21.898417486993875,2.2355540960127245,9.430139611588586],[49.91258330787826,2.9511138465378495,9.125381424045969],[-52.83986549522221,4.0807307163045055,8.562629462612275],[19.184940340786092,7.476504896947074,7.374967166312413],[21.272053385581597,4.665209562541166,6.799018314422245],[-51.51590249627583,9.999999999999993e-11,6.2547183198421195],[40.14468417813246,17.968629953126058,6.333455928112833],[-11.151877493788408,0.0008507492771157606,6.2736247197634345],[-11.152747034279788,26.614613793270767,6.2726525369531085],[-101.09567416086416,2.006792385482684,8.31189544949946],[-15.87986840327716,2.0000000000999982,8.311895449538696],[-55.64380142375329,10.000000000100021,9.2035700473751]],"stop":6.2547183198421195,"optic":[[1.5198589660059465,1.5140498426,1.5111429175],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.574639335291537,1.5690764020081236,1.5666625091512913],[1.598444701900119,1.5923994219218724,1.589780021948662],[1.812795786635329,1.7995185226689303,1.7938737465515664],[1.5553904824529587,1.5503230748471186,1.5481010815705685]],"score":0.00004550020015534608},"f4gAlt":{"S":[[19.516285257197033,2.42617827262505,8.994548659932873],[52.9135803961771,2.152197059388228,8.662884936975443],[-74.39665424287284,2.0000000009999996,8.181411719467125],[17.813444385144297,8.054062223886808,7.157505011455919],[18.243357247581866,2.1690406421480297,5.853931834436401],[-83.95872636917801,0.14718504679741126,5.612508314344063],[59.51510653821981,15.700995665405419,5.636718587998349],[-11.472121839570594,0.0031767440587462115,5.515451755919818],[-11.486798598705416,20.483808646288992,5.512902161062295],[-53.92912408875942,1.8968712508070156,7.820461441373788],[-13.62940179849664,2.476090540762093,7.820461441812788],[-58.72737227961042,10.000000000999998,8.967944935429408]],"stop":5.612508314344063,"optic":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728602993545,1.56731998567779,1.563386608963828],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]],"score":0.00004236014712993983},"f4n5":{"S":[[19.51628877226219,2.4261778035428625,8.994548699042047],[52.91357795713039,2.152197465623719,8.662885015317611],[-74.39665321772358,2.0000000000999982,8.181411710497148],[17.81344610709823,8.054062476538263,7.15750519789421],[18.2433578093608,2.1690406980067056,5.853932315902558],[-83.95877090334712,0.1471803121953633,5.612508831564532],[59.51509094470336,15.701007397353514,5.636718914755481],[-11.47212011682671,0.003176693576043994,5.51545191372951],[-11.486796926277265,20.483803493677634,5.51290233805071],[-53.92908207005163,1.896870469878824,7.820461339059086],[-13.629403040318119,2.4760947977999495,7.820461339103176],[-58.72742432091068,10.000000000100016,8.967945659424409]],"stop":5.612508831564532,"optic":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728873554363,1.5673200144991184,1.5633866385024209],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]],"score":0.00004236011072940581}};
const rows=Object.fromEntries(Object.entries(designs).map(([key,c])=>[key,analyze(c)]));
console.log(JSON.stringify(rows));
