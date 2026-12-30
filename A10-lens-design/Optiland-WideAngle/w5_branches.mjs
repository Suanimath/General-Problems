import {inputs,table,judgeZ,moment,env0,bendZ,system,mechanics,unwrapped,correct,dot,transmit} from './w5_rotation.mjs';

// Two glass intervals, one air gap, one trailing free space.
// Surface powers p,q,l,r. Matrix A,B,C,D at the front of next group.
// q is the back power of the first interval. y is trailing distance.
// U=T_b R_l T_x R_q T_a. The off-diagonal element U_B=B-yD fixes l.
// Then U_A=( (1-xq) U_B - b ) / (a+x-a x q).
function dblock(s,j=0,w=1){
 let a=s.phys,A=1,B=0,C=0,D=1,n=1,P=0;
 for(let i=2*j;i<2*j+4;i++){
    let m=i%2===0?s.ns[i>>1][w]:1,p=(m-n)*a[i];
    P+=p/(n*m);C-=p*A;D-=p*B;
    A+=a[16+i]*C/m;B+=a[16+i]*D/m;n=m;
 }
 return [A,B,C,D,P];
}
function reform(S,J,j=0,x0=null,y0=null,t10=null,t20=null,fixed=null,offset=0){
 const k=2*j,n=J.ns[j][1],m=J.ns[j+1][1],d=S.phys;
 const x=x0??d[17+k],y=y0??d[19+k],t1=t10??d[16+k],t2=t20??d[18+k],a=t1/n,b=t2/m;
 let [A,B,C,D,P]=dblock(S,j);A-=y*C;B-=y*D;
 function block(q){
   let u=a+x*(1-a*q),w=1-a*q;
   let pn=((1-x*q)*B-b-u*A)/B,ln=(u+b*w-B)/b,r=((B-u)/b-D)/B;
   let loss=(pn+q*u)/n+(ln+r*u)/m-u*(P+offset);
   return [loss,pn/u,ln/u,r];
 }
 let Q;
 if(fixed===null){
    let C0=block(0)[0],R0=block(.1)[0],L0=block(-.1)[0],B0=(R0-L0)*5,A0=50*(L0+R0-2*C0);
    let det=B0*B0-4*A0*C0;if(det<0)return [];
    let z=-.5*(B0+(B0>=0?1:-1)*Math.sqrt(det));
    Q=[C0/z,z/A0];
 }else Q=[fixed*(1-n)];
 return Q.map(q=>{
    let [c,p,l,r]=block(q),u=d.slice();
    u.splice(k,4,p/(n-1),q/(1-n),l/(m-1),r/(1-m));
    u.splice(k+16,4,t1,x,t2,y);
    let out={phys:u,al:J.al,ns:J.ns},t=dblock(out,j),z=dblock(S,j);
    return {j,S:out,curves:u.slice(k,k+4),P:t[4]-z[4],ABCD:Math.max(...t.slice(0,4).map((v,i)=>Math.abs(v-z[i])))};
 });
}
// Explore the two algebraic sheets without a linearized surface step.
// Preserve the d-line paraxial map exactly, and Petzval where requested.
// Finite pupil score is for ranking only. Inputs are actual spectra.
function branch2(T,S,j=0,trials=4800,seed=4517,opt={}){
 let start=Date.now(),stats={calls:0,rays:0,aims:0,rejected:0},a=S.phys,k=16+2*j;
 let sum=a.slice(k,k+4).reduce((b,v)=>b+v),orig=[a[k],a[k+1],a[k+2],a[k+3]];
 const x=T.wg,cat=Object.keys(x).filter(id=>Math.max(...T.ab[id])<.022);
 let R0=judgeZ(bendZ(S.phys),S,moment(7,9,.8),stats,[6,8],1).R;
 const rng=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296};
 const names=opt.choose??[null,null],pick=(list,base)=>{
     if(!list)return base;
     return list[Math.floor(list.length*rng())];
 };
 const idx=S.ns.map((z,i)=>Object.keys(x).find(id=>z.every((v,a)=>Math.abs(v-x[id][a])<1e-10&&Math.abs(S.al[i][a]-T.ab[id][a])<1e-10)));
 let rec={j,trials,orig,seed,count:[0,0],cheap:[0,0],valid:[0,0],binned:0},best={},worst=0;
 const angle=(a,b)=>Math.abs(a-b);
 for(let i=0;i<trials;i++){
   let t1=2.00006,t2=2.00006,g=.0003,h=j===6?12.00006:.0003;
   let delta=sum-t1-t2-g-h;
   let f1=rng(),f2=rng(),f3=rng();
   let ids=[pick(names[0],idx[j]),pick(names[1],idx[j+1])],J={ns:S.ns.slice(),al:S.al.slice(),phys:S.phys};
   ids.forEach((id,y)=>{J.ns[j+y]=x[id];J.al[j+y]=T.ab[id]});
   let b1=f1*f1*(j===0?.16:.75),b2=f2*(j===0?.16:.92)*(1-b1);
   t1+=b1*delta;t2+=b2*delta;delta*=1-b1-b2;
   let rate=j===0?.65+.35*f3:f3;g+=delta*rate;h+=delta*(1-rate);
   let alt=null;
   if(opt.sweep){
      let cmin=opt.sweep[0],cmax=opt.sweep[1];alt=cmin+(cmax-cmin)*rng();
   }
   let ps=reform(S,J,j,g,h,t1,t2,alt);
   for(let [l,z]of ps.entries()){
      rec.count[l]++;let q=z.S.phys;
      if(!z.curves.every((v,m)=>Math.abs(v)*R0[2*j+m]<1.1))continue;
      if(z.ABCD>1e-8)continue;
      rec.cheap[l]++;

      let env=env0(),v=new Float64Array(13),Z=0,offsets=0,A=0;
      try{
         for(let theta of [0,20,30]){
           let ref=0,dx=0,xx=0;
           for(let w of [1,0,2]){
             let sys=system(q,J.ns,theta,w,env);if(w===1)ref=sys.chief[1];
             let cen=0,ed=0;
             for(let [r,b]of [[0,0],[0,.66],[0,-.66],[.66,0],[0,1],[0,-1],[1,0]]){
                sys.trace(r,b,v);
                dx+=v[1]-ref;xx+=v[0]*v[0]+(v[1]-ref)**2;
                if(r===0&&b===0)cen=2*Math.log(transmit(v,J.al,w));
                else if(r===1||Math.abs(b)===1)ed+=2*Math.log(transmit(v,J.al,w))/3;
             }
             A+=(cen-ed)/9;
           }
           Z+=(xx/21-(dx/21)**2)/3;
         }
         let check=mechanics(q,env),err=0;
         for(let [p,s]of check.con.entries()){
           if(s<0)err+=Math.abs(s)*(p<31?1:p<=60?.07:.25);
         }
         if(!Number.isFinite(Z)||check.walk<-.005||err>.64)continue;
         rec.valid[l]++;worst=Math.max(worst,z.ABCD);
         let bin=Math.floor((z.curves[1]+.16)*65),key=l+'-'+bin;
         let rank=Math.sqrt(Math.max(0,Z))+err+.8*Math.abs(z.P)-.015*A;
         let row={S:z.S,ids,i,l,rank,A,rms:Math.sqrt(Math.max(0,Z)),err,slack:check.slack,P:z.P,ABCD:z.ABCD};
         if(!best[key]||best[key].rank>rank)best[key]=row;
      }catch(e){stats.rejected++}
      finally{stats.calls++;stats.rays+=env.launched;stats.aims+=env.aimed}
   }
 }
 return {...rec,worst,stats,rows:Object.values(best).sort((a,b)=>a.rank-b.rank),ms:Date.now()-start};
}
// In reduced coordinates (height, n angle), preserve the matrix from the
// rear of E4 to the front of E7. Set new left gap X, thicknesses b*n,e*m.
// With p=(n-1)c8, j=(m-n)cJ, r=(1-m)c11 the B entry before end refractions
// is b+e-bej. It determines the right gap y. The A,D entries determine
// p and r. Petzval reduces to a rational quadratic function of j.
function block(S,w=1){
 let a=S.phys,n=1,A=1,B=a[23],C=0,D=1,P=0;
 for(let i=8;i<=11;i++){
    if(i===9&&a[25]===0&&a[9]===a[10])continue;
    let m=(i%2===0)?S.ns[i>>1][w]:1,p=(m-n)*a[i];
    P+=p/(n*m);C-=p*A;D-=p*B;
    A+=a[16+i]*C/m;B+=a[16+i]*D/m;
    n=m;
 }
 return [A,B,C,D,P];
}
function blockGlue(origin,candidate,x,t5,t6,v=null){
 let s=candidate,a=s.phys.slice(),n=s.ns[4][1],m=s.ns[5][1],b=t5/n,e=t6/m;
 let [A,B,C,D,P]=block(origin),U=D-x*C;
 function get(j){
   let Q=b+e-b*e*j,y=(B-x*A-Q)/U;
   let p=1-e*j-A+y*C,r=1-b*j-U,L=p/n+Q*(j/(n*m)-P)+r/m;
   return {j,Q,y,p:p/Q,r:r/Q,L};
 }
 // Q depends on j, so after multiplying by Q this is quadratic.
 let w=get(0).L,z=get(1).L,sq=-b*e/(n*m),linear=z-sq-w;
 let det=linear*linear-4*w*sq;
 let js=[];
 if(v!==null)js=[(m-n)*v];
 else if(det>=0){
   let u=-.5*(linear+(linear>=0?1:-1)*Math.sqrt(det));
   js=[w/u,u/sq];
 }
 return js.map(j=>{
    let {y,p,r}=get(j),d=a.slice();d[8]=p/(n-1);d[9]=d[10]=j/(m-n);d[11]=r/(1-m);
    d[23]=x;d[24]=t5;d[25]=0;d[26]=t6;d[27]=y;
    let S={phys:d,ns:s.ns,al:s.al},q=block(S);
    return {S,j,y,det,err:Math.max(...q.slice(0,4).map((v,i)=>Math.abs(v-[A,B,C,D][i]))),dP:q[4]-P,ttl:d.slice(16,32).reduce((a,b)=>a+b)};
 });
}
function shapeFit(S,D,steps=16,lm=2e-6,cap=.72,f=1,freeze={},geometry=0){
 let h=moment(5,7,.8),book={calls:0,aims:0,rays:0,rejected:0};
 let z0=bendZ(D.phys),ref=unwrapped(bendZ(S.phys),S,h,1,book);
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
export {dblock,reform,block,blockGlue,shapeFit,branch2};
if(process.argv[1]?.endsWith("w5_branches.mjs")){
 const T=inputs(),S=table("KWp3");
 for(let j of [0,4,5,6]){
   let r=branch2(T,S,j,1200,4517);
   console.log(JSON.stringify(r));
 }
}

