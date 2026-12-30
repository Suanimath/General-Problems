/* Small independently metered V8 probes for the tangent stop, using
   d5_crossfit.mjs as the real-ray implementation and d5gc_conic_v8.mjs
   as the independently interpolated quadratic. Exploratory use only. */
function opticalRow(c,glass,j){
  const [n,m]=glass.map(a=>a[j]);
  const [A,B,D,E]=c.c;
  let X=1,Y=0,Z=0,T=1;
  for(let k=0;k<4;k++){
    let ni=[1,n,1,m][k],nj=[n,1,m,1][k];
    let p=(nj-ni)*c.c[k];
    Z-=p*X;T-=p*Y;
    let d=c.lengths[k]/nj;
    X+=d*Z;Y+=d*T;
  }
  return {X,Y,Z,T};
}
function anchorFrame(x,model){
 const c=model.shape(x.z,x.glass);
 c.lengths=[...x.z.slice(3,6).map(a=>10*a/c.f),c.Zd+x.z[6]*.1/c.f];
 const ref=[0,1,2].map(j=>opticalRow(c,x.glass,j)),y=c.target.slice();
 for(let j of [0,1]){
    const {X,Y,T}=ref[2*j],a=X+x.change[j],b=Y+x.change[j+2];
    y[2+j]=(1-a*T)/b;y[4+j]=a/y[2+j]-ref[1].X;
 }
 return {...x,...c,ref,corrected:y};
}
function descriptors(g,s=0){
 const [a,b,c]=g;let V=(b-1)/(a-c),P=(b-c)/(a-c),slope=P*(1-P)/V;
 return {n:b,V,P,slope,J:P+s*slope};
}
function sampleGroup(data,names,base,size){
 const origin=base.glass.map((g,i)=>descriptors(g,base.xy[i]));
 return origin.map((a,i)=>{
    let cut=(origin[0].V+origin[1].V)/2,table=[];
    for(let id of names){
      let d=descriptors(data[id],base.xy[i]);
      if((d.V<cut)!==(i===0))continue;
      let dn=(d.n-a.n)/.025,dv=(d.V-a.V)/3,dj=(d.J-a.J)/.003;
      table.push({id,near:dn**2+dv**2,solar:dj**2+dv**2+.05*dn**2,disp:dj**2+.1*dv**2,hard:dn**2+dj**2+.1*dv**2});
    }
    let cells=new Set();
    for(let name of ['near','solar','disp','hard']){
      table.sort((a,b)=>a[name]-b[name]);
      let limit=cells.size+size;
      for(let key of table){cells.add(key.id);if(cells.size===limit)break}
    }
    return [...cells];
 });
}
function matched(base,g){
 let v=base.z.slice();
 for(let j=0;j<3;j++)v[j]*=(base.glass[j>>1][1]-1)/(g[j>>1][1]-1);
 for(let j=0;j<2;j++)v[3+2*j]*=g[j][1]/base.glass[j][1];
 return v;
}
function options(base,g,M,codes=[1,1/4,1/32,1/256]){
 let z=matched(base,g),m=M.shape(z,g);
 let rows=[{family:'raw',code:0,z:base.z.slice()},{family:'d',code:0,z}],work={sets:0,roots:0,closed:0,physical:0};
 for(const [family,goal]of [['same',base.target],['projected',base.corrected]]){
    for(const w of codes){
       let a=m.target.map((t,j)=>t+(goal[j]-t)*w);
       let system=M.field(g,a),x=system.preferX;
       work.sets++;
       for(const root of system.roots(x)){
          work.roots++;
          let cand=system.geometry(root,x,base.f),v=cand.z;
          if(!v.every(Number.isFinite))continue;
          let r=M.shape(v,g),e=Math.max(...r.target.map((k,j)=>Math.abs(k-a[j])));
          if(!(e<1.e-8))continue;
          work.closed++;
          if(v[0]<0||v[0]>=15||v[3]<.2||v[5]<.2||v[4]<0||Math.max(...v.slice(3,6))>90||r.Zd<.1)continue;
          if(Math.max(...r.c.map(Math.abs))>22)continue;
          if(Math.max(...v.slice(0,6).map((k,j)=>Math.abs(k-z[j])/(1+Math.abs(k))))<1.e-8)continue;
          rows.push({family,code:w,z:v,residual:e,sigma:r.xy});
          work.physical++;
       }
    }
 }
 return {rows,work};
}
function makeCounters(){
 return {calls:0,started:0,done:0,grad:0,invalid:0};
}
function screening(source,data,names,size,anneal=[1,1/4,1/32,1/256]){
 let stamp=Date.now(),M=inverseFactory(real()),a=anchorFrame(source,M),groups=sampleGroup(data,names,a,size);
 let counts=makeCounters(),work={sets:0,roots:0,closed:0,physical:0};
 let P=pupil(2,6),results=[],choices={};
 let reg=trace(a.z,a.glass,pupil(16,64),a.f,false,a.z[6]*.1);
 for(let i of groups[0])for(let j of groups[1]){
   if(i===a.ids[0]&&j===a.ids[1])continue;
   let ids=[i,j],g=ids.map(k=>data[k]),rows=options(a,g,M,anneal);
   for(let k in work)work[k]+=rows.work[k];
   const [h,k]=g.map((l,i)=>descriptors(l,a.xy[i]));
   let thin=Math.abs((h.P-k.P)/(h.V-k.V));
   let bb=null,rr=null,qq=null,dd=null;
   function best(old,row){return !old||row.cost<old.cost?row:old}
   for(let s of rows.rows){
     let r=trace(s.z,g,P,a.f,false,null,counts);
     if(!r){counts.invalid++;continue}
     let cost=r.loss+5*r.con.reduce((v,b)=>v+Math.min(0,b)**2,0);
     if(!Number.isFinite(cost))continue;
     let row={...s,loss:r.loss,cost,guard:r.slack};
     if(s.family==='raw')rr=row;
     if(s.family==='d')dd=row;
     if(s.code===0)bb=best(bb,row);else qq=best(qq,row);
   }
   if(!bb)continue;
   let trial=qq?best(bb,qq):bb;
   choices[trial.family]=(choices[trial.family]||0)+1;
   results.push({ids,thin,rr,dd,bb,qq,trial,shift:qq?bb.cost-qq.cost:null});
 }
 return {source:a.key,f:a.f,groups,ref:{score:reg.loss,slack:reg.slack},anneal,counts,work,choices,rows:results,ms:Date.now()-stamp};
}
function corrected(row,base,data,kind='trial',iterations=[12,9,5],sphere=false){
 const Z=row[kind],ids=row.ids,G=ids.map(k=>data[k]),f=100.999997;
 let stat=makeCounters(),z=Z.z.slice(0,6),logs=[],tick=Date.now();
 const levels=[[3,6],[5,8],[8,12]],lambda=[.001,.0001,.000001];
 const evaluate=(x,pu,df=null)=>{
    let rr=trace(x,G,pu,f,sphere,df,stat);
    if(!rr)stat.invalid++;
    return rr;
 };
 for(let j=0;j<iterations.length;j++){
    const P=pupil(...levels[j]),w=correct(x=>evaluate(x,P),z,iterations[j],lambda[j],.65);
    if(!w)return {ids,kind,stat,logs,failed:true,ms:Date.now()-tick};
    stat.grad+=w.checks;
    z=w.z;
    logs.push({loss:w.r.loss,guard:w.r.slack,calls:w.count,checks:w.checks});
 }
 let lo=evaluate(z,pupil(16,64)),hi=lo?evaluate(z,pupil(32,128),lo.df):null;
 // No restarting with a different stop convention is hidden in this count.
 let eligible=!!(hi&&Math.min(lo.slack,hi.slack)>=0&&Math.min(lo.walk,hi.walk)>=0);
 return {ids,kind,sphere,f,stat,logs,initial:Z.family,weight:Z.code,grid:lo?.loss,dense:hi?.loss,eligible,
   slack:lo?.slack,guard:hi?.slack,walk:hi?.walk,fc:hi?.fc,ms:Date.now()-tick,
   z:lo?[...z,10*lo.df,.5,f-100]:null};
}
function table(screen,excluded=[],limit=6){
  let set=new Set(excluded.map(p=>JSON.stringify(p)));
  let rows=screen.rows.filter(a=>!set.has(JSON.stringify(a.ids)));
  const top=label=>rows.slice().filter(a=>a[label]).sort((a,b)=>a[label].cost-b[label].cost).slice(0,limit);
  let alt=top('trial'),d=top('bb'),thin=rows.slice().sort((a,b)=>a.thin-b.thin).slice(0,limit);
  let changed=rows.filter(v=>v.shift>0).sort((a,b)=>a.trial.cost-b.trial.cost).slice(0,limit);
  return {direct:d,transfer:alt,changed,thin};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const cat={...read('glass.json'),...read('runs/r2_qualify.json').frozen_n_and_k};
const index=read('runs/d5gc_source.json').catalog.indices.map(i=>Object.keys(cat)[i]);
const ray=fs.readFileSync('d5_crossfit.mjs','utf8');
const engine=ray.slice(ray.indexOf('function dot('),ray.indexOf('\nfunction measure('));
const conic=fs.readFileSync('d5gc_conic_v8.mjs','utf8').split('// NODE_ENTRY')[0];
const branch=fs.readFileSync('d5gc_lift_v8.mjs','utf8').split('// NODE_ENTRY')[0];
const calc=new Function(conic+engine+branch+';return {screening,table,corrected}');
const funcs=calc();
function key(k){
 const design=read('models/'+k+'.json');
 const diag=read('runs/d5gc_target.json').find(a=>a.key===k);
 return {key:k,ids:design.ids,glass:design.ids.map(i=>cat[i]),z:design.z,change:diag.target['1.0'].change};
}
const result=funcs.screening(key(process.argv[2]||'d5_bestApex'),cat,index,Number(process.argv[3]||4));
console.log(JSON.stringify(result));
