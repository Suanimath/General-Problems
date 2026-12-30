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
// Each channel is one ray. The air line at the stop's *vertex*
// is a four-coordinate line, independent of the cut sag and of
// which half will be sampled next. Slot 5 is the fixed physical stop.
const optic={"raw":[[19.51628877805907,2.42617780796696,8.994548711163423],[52.91357796087123,2.1521974656074967,8.662885026098657],[-74.39665323112791,2.0000000010000005,8.181411721469107],[17.81344611062433,8.054062481426673,7.157505208504323],[18.243357813910933,2.169040702721944,5.853932325787462],[-83.95877089128714,0.14718030847304242,5.612508831363291],[59.515090947087685,15.701007401123292,5.636718923450869],[-11.472120119190418,0.003176693652972022,5.515451923135119],[-11.486796928429213,20.48380350084975,5.512902347435578],[-53.929082097546214,1.8968704761511117,7.820461349776397],[-13.629403044206136,2.4760947856692184,7.820461350215395],[-58.727424301041054,10.00000000099999,8.96794566764178]],"score":0.00004236011078344606,"names":["SUMITA:K-LaFK65","NSG:Pilkington-Optiwhite","SUMITA:K-LaFK65","HIKARI:E-LF6","OHARA:S-LAH79","LZOS:Bassarab"],"optical":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728873554363,1.5673200144991184,1.5633866385024209],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]]};
const angles=[0,7,10,12,14];
function swap6(G) {
 let {raw, optical}=optic;
 return raw.map(([R,t,h],i)=>{
   let n=optical[i>>1][1],m=G[i>>1][1];
   return [R*(m-1)/(n-1),i%2?t:t*m/n,h]
 });
}
function config(G){
 let S=swap6(G),{ap,A,C}=system(S,G),f=-1/C;
 return {S,ap,f,stop:ap[0]*f/(2*4.0799999999),A,C}
}
function split(c,G,Q) {
 let v=physical(c,G,Q);
 if(!v)return;
 let out=[],q=0;
 for(let deg of angles)for(let k=0;k<3;k++)for(let [x,y]of Q){
   let z=segment([v.seed[q++],v.seed[q++],0,Math.tan(deg*Math.PI/180)],c.S,G,k,0,6);
   if(!z)return;
   out.push(z)
 }
 return out
}
function segment(ray,S,G,k,i0,i1){
 let [x,y,l,m]=ray,n=1,w=1/Math.sqrt(1+l*l+m*m),u=l*w,v=m*w;
 if(i0===6){x+=l*S[5][1];y+=m*S[5][1]}
 for(let i=i0;i<i1;i++){
    let c=1/S[i][0],b=w-c*(x*u+y*v),h=x*x+y*y,si=b*b-c*c*h;
    if(!(b>0&&si>0))return;
    let a=Math.sqrt(si),e=c*h/(b+a),z=e*w;
    x+=e*u;y+=e*v;
    let g=i%2?1:G[i>>1][k],r=n/g,p=Math.sqrt(1-r*r*(1-si))-r*a;
    u=r*u-p*c*x;v=r*v-p*c*y;w=r*w+p*(1-c*z);n=g;
    if(!(w>0))return;
    let t=((i===i1-1&&i1===6?0.:S[i][1])-z)/w;
    x+=u*t;y+=v*t;
 }
 return [x,y,u/w,v/w];
}
function feature(r,Q){
 let X=[],p=0;
 for(let f of angles){
    let mean=0;
    for(let i=0;i<3*Q.length;i++)mean+=Q[i%Q.length][2]*r[p+i][1]/3;
    for(let i=0;i<3*Q.length;i++){
       let t=Math.sqrt(Q[i%Q.length][2]/15)*1000;
       let [x,y]=r[p++];X.push(t*x,t*(y-mean))
    }
 }
 return X
}
function pairRows(ri,r0,C,G,Y0,Q){
 let out=ri.map(()=>[]),q=0;
 for(let i=0;i<r0.length;i++){
    let k=Math.floor(i/Q.length)%3,h=[.00002,.00002,1.e-6,1.e-6];
    const evaluate=(r)=>segment(r,C.S,G,k,6,12);
    let a=evaluate(r0[i]);
    if(!a)return;
    let t=[];
    for(let j=0;j<4;j++){
       let m=r0[i].slice(),p=m.slice();
       m[j]-=h[j];p[j]+=h[j];
       let A=evaluate(p),B=evaluate(m);
       if(!A||!B)return;
       t.push([(A[0]-B[0])/(2*h[j]),(A[1]-B[1])/(2*h[j])])
    }
    for(let id=0;id<ri.length;id++){
       let e=ri[id][i],b=a.slice(0,2),y=evaluate(e);
       if(!y)return;
       for(let j=0;j<4;j++)for(let k=0;k<2;k++)b[k]+=t[j][k]*(e[j]-r0[i][j]);
       out[id].push([y,a,b])
    }
 }
 return out
}

const glasses=[[["OHARA:S-LAL11",[1.6662945995731475,1.6582955979335852,1.654812550513609]],["HIKARI:LAK7",[1.659340404664012,1.6515991345810621,1.648212036206091]],["SUMITA:K-LaKn5",[1.6581046952335077,1.6500001425630404,1.6464771598930799]],["OHARA:BAH13",[1.679371644211828,1.6689214273180237,1.6645025449322526]],["HIKARI:E-SF5",[1.687558598516688,1.672700021427268,1.6666072393627107]]],[["CDGM:H-K3",[1.5100204372365524,1.5046299180047615,1.5022233989330445]],["OHARA:FTL10",[1.5075768701544874,1.5013717932605872,1.4986872731020286]],["OHARA:S-FPL51Y",[1.5012582377016528,1.4970032441169028,1.4951328435175817]],["CDGM:D-K59-25",[1.522623334945747,1.5169797068772501,1.5144701740408046]],["OHARA:S-TIL1",[1.5565439659648246,1.5481408908508596,1.544571714201872]]],[["OHARA:S-LAL11",[1.6662945995731475,1.6582955979335852,1.654812550513609]],["HIKARI:LAK7",[1.659340404664012,1.6515991345810621,1.648212036206091]],["SUMITA:K-LaKn5",[1.6581046952335077,1.6500001425630404,1.6464771598930799]],["OHARA:BAH13",[1.679371644211828,1.6689214273180237,1.6645025449322526]],["HIKARI:E-SF5",[1.687558598516688,1.672700021427268,1.6666072393627107]]],[["HIKARI:LF6",[1.5766728602993545,1.56731998567779,1.563386608963828]],["OHARA:PBL21",[1.5825660177966825,1.573091748543509,1.5691056062521476]],["CDGM:QF3",[1.5848216104634987,1.5750260465115091,1.5708974232389226]],["OHARA:BAL15Y",[1.5633133991738513,1.556711233137349,1.5538260262361547]],["HIKARI:Q-PSKH4S",[1.5985858973276068,1.5924500103548296,1.589733292446679]]],[["CDGM:H-ZLAF92",[2.0284869772898024,2.0033001855781087,1.993055088347063]],["SCHOTT:LASF35",[2.047015266955624,2.0220402655664067,2.01184500872847]],["HOYA:FDS24",[1.9486539333083504,1.9211887998393677,1.9102008005738988]],["HOYA:TAFD37A",[1.9174194697943583,1.9004298177460524,1.8933260531486942]],["OHARA:LAH55",[1.8485165567707917,1.8348069979230712,1.8289768957504482]]],[["CDGM:H-K7",[1.5206821442975067,1.5147800397156217,1.5121923130128097]],["OHARA:L-BSL7",[1.5219053544939998,1.5163296185630466,1.5138459058323628]],["CDGM:H-K10",[1.5242979371821532,1.5181800096351696,1.515507676112388]],["OHARA:NSL5",[1.5285725714788645,1.5224939164628668,1.5198338890834604]],["HOYA:FCD705",[1.5553904824529587,1.5503230748471186,1.5481010815705685]]]];
let Q=quadrature(5,8),O=optic.optical,C0=config(O),r0=split(C0,O,Q);
let cases=[];
for(let j=-1;j<5;j++){
 let F=O.slice();
 if(j>=0)for(let k=0;k<3;k++)F[k]=glasses[k][j][1];
 let r=split(config(F),F,Q);
 if(r)cases.push({r,F,j});
}
const samples=cases.map(q=>q.r);
let rows=[],base=pairRows(samples,r0,C0,O,null,Q);
const norm=u=>Math.sqrt(sum(u.map(sq))),sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i]);
for(let j=-1;j<5;j++){
   let R=O.slice();
   if(j>=0)for(let k=3;k<6;k++)R[k]=glasses[k][j][1];
   let c=pairRows(samples,r0,config(R),R,null,Q);
   if(!c)continue;
   for(let i=0;i<cases.length;i++){
     let G=cases[i].F.slice(0,3).concat(R.slice(3)),S=config(G),exact=physical(S,G,Q);
     if(!exact)continue;
     let h=t=>feature(t,Q);
     let y=c[i].map(r=>r[0]),f=base[i].map(r=>r[0]);
     let l=y.map((_,k)=>add(f[k],sub(c[i][k][1],base[i][k][1])));
     let b=y.map((_,k)=>add(f[k],sub(c[i][k][2],base[i][k][2])));
     let compare=t=>norm(sub(h(t),exact.result));
     if(compare(y)>1.e-7)throw Error('direct');
     rows.push({front:cases[i].j,rear:j,reference:exact.rms,direct:compare(y),
       linear:compare(l),joined:compare(b),angle:compare(c[i].map(p=>p[2])),predicted:norm(h(b)),margin:Math.min(...exact.slack)});
   }
}
console.log(JSON.stringify(rows));
