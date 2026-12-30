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
}function along(c,r,n,m){
 function f(a){
   let y=bestShift(c,a,n,m,r).map(t=>t.separation);
   return {a,y,q:y[0]-y[2]};
 }
 function v(q){return [q.q,...q.y];}
 let samples=Array.from({length:29},(_,i)=>f(i*.5));
 let roots=[];
 for(let k=0;k<4;k++){
    let u=[];
    for(let j=2;j<samples.length;j++){
      let a=samples[j-1].a,b=samples[j].a,z=v(samples[j-1])[k];
      if(z*v(samples[j])[k]>=0)continue;
      for(let i=0;i<16;i++){
         let t=(a+b)/2;
         if(v(f(t))[k]*z>=0)a=t;else b=t;
      }
      u.push((a+b)/2)
    }
    roots.push(u)
 }
 return {r,n,m,roots,samples};
}
function clipRoots(c,a,n,m) {
 return [0,1,2].map(k=>{
    function f(r){return bestShift(c,a,n,m,r)[k].separation}
    let lo=.05,hi=1,z=f(lo);if(f(hi)*z>0)return null;
    for(let i=0;i<24;i++){
      let mid=(lo+hi)/2;
      if(f(mid)*z>=0)lo=mid;else hi=mid;
    }
    return (lo+hi)/2;
 })
}
const c={"S":[[19.51628877226219,2.4261778035428625,8.994548699042047],[52.91357795713039,2.152197465623719,8.662885015317611],[-74.39665321772358,2.0000000000999982,8.181411710497148],[17.81344610709823,8.054062476538263,7.15750519789421],[18.2433578093608,2.1690406980067056,5.853932315902558],[-83.95877090334712,0.1471803121953633,5.612508831564532],[59.51509094470336,15.701007397353514,5.636718914755481],[-11.47212011682671,0.003176693576043994,5.51545191372951],[-11.486796926277265,20.483803493677634,5.51290233805071],[-53.92908207005163,1.896870469878824,7.820461339059086],[-13.629403040318119,2.4760947977999495,7.820461339103176],[-58.72742432091068,10.000000000100016,8.967945659424409]],"stop":5.612508831564532,"optic":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728873554363,1.5673200144991184,1.5633866385024209],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]],"score":0.00004236011072940581};
const rows={along:[.05,.5,1].map(r=>along(c,r,5,12)),dense:along(c,1,8,20),clips:[[5,12],[8,20],[16,32]].map(([n,m])=>clipRoots(c,14,n,m))};
console.log(JSON.stringify(rows));
