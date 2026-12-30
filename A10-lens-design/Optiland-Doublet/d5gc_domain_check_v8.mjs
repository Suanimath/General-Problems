// Evaluate both tensor patches on the three known optical systems.
function domainCheck(src,bits=256){
 const op=binaryBall(bits),{r,add,sub,mul,div,eq,fl,bound}=op;
 const a=firstRows(op,src),u=a.h.c[0],s=div(1,a.h.c[1]);
 function row(p,t){
   const v=sub(1,t);
   while(p.length>1)p=p.slice(1).map((x,j)=>add(mul(v,p[j]),mul(t,x)));
   return p[0];
 }
 return [0,1].map(mode=>{
   const range=mode?[.00625,1]:[0,1],m=domainMatrices(op,src,src.glass,0,[0,0],range,mode);
   const v=sub(mode?s:a.t[0],div(mode?'6.25':2,a.f)),z=div(v,add(v,1));
   const x=div(sub(div(mul(u,r('6.25')),a.f),r(range[0])),sub(1,r(range[0])));
   const raw=Object.fromEntries(Object.entries(m.start).map(([k,p])=>[k,row(p.map(q=>row(q,x)),z)]));
   const w=Object.fromEntries(Object.entries(raw).map(([k,p])=>[k,p[0]>0n?1:p[1]<0n?-1:0]));
   const pass=w.quartic===0&&[w.P*w.d*w.R,w.tmargin*w.R*w.H,w.zmargin*w.H,w.PF*w.d,
     w.PR*w.d*w.G,w.left*w.d,w.right*w.d,w.total,w.front].every(x=>x>0);
   if(!pass)throw Error('known geometry excluded '+src.key+' '+mode);
   return {key:src.key,bits,mode,u:fl(u),s:fl(s),mask:w,quartic:bound(raw.quartic),pass};
 });
}
// NODE_ENTRY
import fs from 'node:fs';
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const f=new Function(['conic','reverse','lift','blowup','domain','domain_check'].map(k=>pre('d5gc_'+k+'_v8')).join('\n')+';return domainCheck')();
console.log(JSON.stringify(JSON.parse(fs.readFileSync('runs/d5gc_v8_dual.json','utf8')).inputs.flatMap(a=>f(a))));

