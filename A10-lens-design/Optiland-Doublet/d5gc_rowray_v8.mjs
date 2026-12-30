/* Diagnostic examples of the exact first rows and their actual rays. */
function sensorCandidates(examples){
 const entries=[[1,.19,1.64],[2,.2,.91],[2,.2,.914],[2,.2,.92]];
 return entries.map(([j,lambda,u])=>{
   const tick=Date.now(),x=examples[j],g=x.glass,f=100+x.z[8],stats=makeCounters();
   const s=reverseTrial({...x,focusAligned:true},g,lambda,u/(f*x.z[0]/100),256,80,true);
   const physical=s.branches.filter(q=>q.unique&&!q.failures.length);
   const trials=physical.map(q=>{
     const z=q.z,shift=z[6]/10,n=g[0][1],a=Math.PI/60,T=10*z[3]/f,r=100/(f*z[1]);
     const ray=[.82,.99,.999999,1].map(k=>{
        const X=k*6.25/f*u*Math.cos(a)+Math.sin(a);
        const V=n*Math.sin(a-Math.asin(X)+Math.asin(X/n));
        return {k,T,r,X,V,sine:(X+V*(u*(T+r)-1))/(u*r)};
     });
     const small=trace(z,g,pupil(16,64),f,false,shift,stats),free=trace(z,g,pupil(16,64),f,false,null,stats);
     if(!free)return {ray,z,failure:'propagation'};
     const high=trace(z,g,pupil(32,128),f,false,free.df,stats),path=[];
     let v=z.slice(0,6),steps=0;
     for(let [a,b,k]of [[3,8,24],[5,12,16],[8,24,12]]){
        const p=pupil(a,b),fn=w=>trace(w,g,p,f,false,null,stats),q=correct(fn,v,k,.00003,.65);
        if(!q)break;
        v=q.z;stats.grad+=q.checks;steps+=q.path.length;
        path.push({start:q.raw.loss,end:q.r.loss,count:q.count,jac:q.checks,walk:q.r.walk,min:q.r.slack});
     }
     const s=trace(v,g,pupil(16,64),f,false,null,stats);
     const d=s?trace(v,g,pupil(32,128),f,false,s.df,stats):null;
     const finish=s?{z:[...v,10*s.df,.5,f-100],score:s.loss,dense:d?.loss,min:s.slack,walk:s.walk,cos:s.qmin}:null;
     return {z,ray,fixed:small?.loss,refocused:free.loss,refocused_dense:high?.loss,slack:free.slack,walk:free.walk,
        cos:free.qmin,df:free.df,path,steps,finish};
   });
   return {j,lambda,u,key:x.key,stats,roots:s.branches.length,physical:physical.length,trials,ms:Date.now()-tick};
 });
}
// NODE_ENTRY
import fs from 'node:fs';
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const src=fs.readFileSync('d5_crossfit.mjs','utf8');
const build=['conic','reverse','lift','quartic','rowray'].map(k=>pre('d5gc_'+k+'_v8'));
const run=new Function(build.join('\n')+src.slice(src.indexOf('function dot('),src.indexOf('\nfunction measure('))+';return sensorCandidates')();
console.log(JSON.stringify(run(JSON.parse(fs.readFileSync('runs/d5gc_v8_dual.json','utf8')).inputs)));

