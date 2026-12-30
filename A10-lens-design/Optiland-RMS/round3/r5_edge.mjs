function nearTwin(R){
let S=R.raw,N=R.optical.map(x=>x[1]);
let data=N.map((n,i)=>{
 let [rf,ct,x]=S[i*2], [rb,g,y]=S[i*2+1];
 let a=(n-1)/rf,b=(1-n)/rb,e=ct/n,p=a+b-e*a*b,l=e*b/p,r=e*a/p;
 return {n,i,ct,g,ap:Math.max(x,y),a,b,e,p,l,r,petzval:(a+b)/n}
})
function look(j){
  let i=data[j],k=data[j+1]
  let H=1-i.p*i.l,K=1-k.p*k.r,E=i.e,F=k.e;
  let U=(i.p*i.l)**2/(i.n*E),V=(k.p*k.r)**2/(k.n*F);
  let root=(U*F-V*E)/(U*K+V*H),lo=(2/i.n-E)/H,hi=(F-2/k.n)/K;
  let d=(u)=>u*(U/(E+H*u)-V/(F-K*u))
  let w=Math.sqrt(U*E),y=Math.sqrt(V*F),peak=Math.max(lo,Math.min(hi,(w*F-y*E)/(w*K+y*H)))
  let after=[i,k].map(({p,n,l,r,ap},z)=>{
    if(z)l-=root;else r+=root;
    let e=l+r-p*l*r,ct=n*e;
    let cf=p*r/e/(n-1),cb=-p*l/e/(n-1);
    let f=c=>c*ap**2/(1+Math.sqrt(1-(c*ap)**2))
    return {ct,rf:1/cf,rb:1/cb,edge:ct+f(cb)-f(cf),margin:1-Math.max(Math.abs(cf),Math.abs(cb))*ap}
  })
  return {lens:j+1,root,H,K,centerWindow:[lo,hi],inside:lo<=root&&root<=hi,peak,interval:[Math.min(d(lo),d(hi)),d(peak)],after}
}
return {data,total:data.reduce((s,x)=>s+x.petzval,0),estimates:[0,1,3,4].map(look)}
}
function clearance(R,op){
const data=op.data;
function margin(j,u,w){
  const S=R.raw.map(y=>y.slice());
  S[2*j-1][1]+=w;
  let q=0;
  for(let k=j;k<=j+1;k++){
    let {p,n,l,r}=data[k];if(k==j){l-=w;r+=u}else{l-=u}
    let e=l+r-p*l*r,ct=n*e;
    let cf=p*r/e/(n-1),cb=-p*l/e/(n-1);
    S[2*k][1]=ct;S[2*k][0]=1/cf;S[2*k+1][0]=1/cb;q+=p*(l+r)/(e*n)-data[k].petzval
  }
  let r=k=>data[Math.floor(k/2)].ap;
  let sag=(k,a)=>a*a/(S[k][0]*(1+Math.sqrt(1-(a/S[k][0])**2)));
  let track=S.reduce((a,x)=>a+x[1],0);
  let slack=[80-track];
  for(let k=2*j-1;k<=Math.min(10,2*j+3);k++){
    let a=Math.min(r(k),r(k+1));slack.push(S[k][1]-(k%2?0:2),S[k][1]+sag(k+1,a)-sag(k,a)-(k%2?0:1))
  }
  return {S,u,w,track,q,slack,minimum:Math.min(...slack)}
}
function generate(j,w){
  let i=data[j],k=data[j+1],l=i.l-w;
  let E=l+i.r-i.p*l*i.r,F=k.e;
  let H=1-i.p*l,K=1-k.p*k.r;
  let U=(i.p*l)**2/(i.n*E),V=(k.p*k.r)**2/(k.n*F);
  let d=i.p*(l+i.r)/(i.n*E)-i.petzval;
  let A=-d*H*K-U*K-V*H,B=d*(H*F-K*E)+U*F-V*E,C=d*E*F;
  let disc=B*B-4*A*C;
  if(disc<0)return [];
  return [1,-1].map(sign=>margin(j,(-B+sign*Math.sqrt(disc))/(2*A),w)).sort((a,b)=>Math.abs(b.u)-Math.abs(a.u))
}
let out=[];
for(let j of [4]){
 let samples=[0.,.10025,.1005].flatMap(w=>generate(j,w));
 out.push({lens:j+1,samples})
}
return out;
}
function checkEdge(R,Ss){
 function system(S){
    let A=1,B=0,C=0,D=1,n=1,S0;
    for(let j=0;j<12;j++){
       let m=j%2?1:R.optical[j>>1][1],K=(m-n)/S[j][0],t=S[j][1]/m;
       if(j===5)S0=[A,B];
       C-=K*A;D-=K*B;A+=t*C;B+=t*D;n=m
    }
    function ray(u,theta,colour,limit){
       let y=u,v=Math.sin(theta),w=Math.cos(theta),n=1,g=Infinity,previous=-1;
       let hit=[];
       for(let j=0;j<=limit;j++){
          const c=1/S[j][0],s=w-c*y*v,b=Math.sqrt(s*s-c*c*y*y);
          const L=c*y*y/(s+b),z=L*w;
          y+=L*v;hit.push(y);
          if(j)g=Math.min(g,S[j-1][1]-previous+z);
          previous=z;
          if(j===5&&limit===5)return y;
          const m=j%2?1:R.optical[j>>1][colour],k=n/m,p=Math.sqrt(1-k*k*(1-b*b))-k*b;
          v=v*k-p*c*y;w=w*k+p*(1-c*z);n=m;
          if(!(w>0.))throw Error('nonforward or TIR at '+j);
          y+=(S[j][1]-z)*v/w
       }
       return {y,hit,g}
    }
    let radii=S.map(()=>0),g=Infinity,aim=0;
    let ranges=[];
    for(let deg of [0,7,10,12,14]){
      let values=[],theta=deg*Math.PI/180;
      for(let colour=0;colour<3;colour++){
        for(let sign of [-1,-.65,0,.65,1]){
           const target=sign*S[5][2];
           let y=(target-S0[1]*Math.tan(theta))/S0[0];
           const f=x=>ray(x,theta,colour,5)-target;
           for(let iter=0;iter<18;iter++){
             let a=f(y);if(Math.abs(a)<2e-13)break;
             y-=a*2e-5/(f(y+1e-5)-f(y-1e-5));
           }
           aim=Math.max(aim,Math.abs(f(y)));
           const res=ray(y,theta,colour,11);if(!Number.isFinite(res.y))throw Error('invalid');
           radii=radii.map((r,j)=>Math.max(r,Math.abs(res.hit[j])));
           g=Math.min(g,res.g);values.push(res.y)
        }
      }
      ranges.push((Math.max(...values)-Math.min(...values))*1e3)
    }
    let margin=[];
    let blank=S.map((_,j)=>Math.max(radii[j&~1],radii[j|1]));
    let sag=(c,a)=>a*a/(c*(1+Math.sqrt(1-(a/c)**2)));
    for(let i=0;i<11;i++){
      let a=Math.min(blank[i],blank[i+1]);
      margin.push(Math.min(S[i][1]-(i%2?0:2),S[i][1]+sag(S[i+1][0],a)-sag(S[i][0],a)-(i%2?0:1)));
    }
    return {M:[A,B,C,D],S0,radii,g,aim,meridionalRangeUm:ranges,margin}
 }
 return Ss.map(S=>{try{return system(S)}catch(e){return {error:String(e)}}})
}
const R={"raw":[[19.51628877805907,2.42617780796696,8.994548711163423],[52.91357796087123,2.1521974656074967,8.662885026098657],[-74.39665323112791,2.0000000010000005,8.181411721469107],[17.81344611062433,8.054062481426673,7.157505208504323],[18.243357813910933,2.169040702721944,5.853932325787462],[-83.95877089128714,0.14718030847304242,5.612508831363291],[59.515090947087685,15.701007401123292,5.636718923450869],[-11.472120119190418,0.003176693652972022,5.515451923135119],[-11.486796928429213,20.48380350084975,5.512902347435578],[-53.929082097546214,1.8968704761511117,7.820461349776397],[-13.629403044206136,2.4760947856692184,7.820461350215395],[-58.727424301041054,10.00000000099999,8.96794566764178]],"score":0.00004236011078344606,"names":["SUMITA:K-LaFK65","NSG:Pilkington-Optiwhite","SUMITA:K-LaFK65","HIKARI:E-LF6","OHARA:S-LAH79","LZOS:Bassarab"],"optical":[[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5113190567314616,1.505595931202687,1.5028970557174135],[1.6640318365731808,1.656702914601799,1.6534884744142226],[1.5766728873554363,1.5673200144991184,1.5633866385024209],[2.028496466584546,2.003300068296731,1.9930106629389994],[1.5198589660059465,1.5140498426,1.5111429175]]};
const list=clearance(R,nearTwin(R))[0].samples;const result=checkEdge(R,[R.raw,...list.map(v=>v.S)]);
console.log(JSON.stringify({list,result}));
