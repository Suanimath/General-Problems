/* Small selected catalog comparisons at identical prescribed sensor rows.
   Only orientation with V_front < V_rear and fixed first curvature.
   All real-ray values are diagnostic, never official challenge results. */
function matchCatalog(entry,pairs,cat,adjust=1,bits=224,depth=78){
 const t=Date.now(),counters=makeCounters(),stats={},rows=[],data=[],f=entry.z[8]+100;
 const count=k=>stats[k]=(stats[k]||0)+1;
 for(let ids of pairs){
    const glass=ids.map(k=>cat[k]);
    try{
      let s=reverseTrial(entry,glass,adjust,1,bits,depth,false);
      if(s.branches.some(a=>!a.unique||a.width>1.e-7)){
         count('refined');s=reverseTrial(entry,glass,adjust,1,300,110,false);
      }
      let metadata=[];
      for(let z of s.branches){
         metadata.push([z.t,z.unique,z.failures,z.width]);
         count('roots');
         if(!z.unique){count('uncertain');continue}
         if(z.failures.length){for(let rule of z.failures)count(rule);continue}
         count('paraxial');
         let a=trace(z.z,glass,pupil(4,10),f,false,null,counters);
         if(!a){counters.invalid++;continue}
         let safe=a.slack>=0&&a.walk>=0;
         if(safe)count('safe');
         let cost=a.loss+5*a.con.reduce((v,h)=>v+Math.min(0,h)**2,0);
         data.push({ids,z:z.z,cost,safe,raw:a.loss,slack:a.slack,walk:a.walk,fc:a.fc});
      }
      rows.push({ids,metadata});
    }catch(e){rows.push({ids,error:String(e)});count('unresolved')}
 }
 data.sort((a,b)=>a.cost-b.cost);
 let top=[];
 for(let row of data.slice(0,6)){
    const g=row.ids.map(k=>cat[k]),s=trace(row.z,g,pupil(16,64),f,false,null,counters);
    if(!s){counters.invalid++;continue}
    const q=trace(row.z,g,pupil(32,128),f,false,s.df,counters);
    if(!q){counters.invalid++;continue}
    top.push({...row,score:s.loss,dense:q.loss,margin:Math.min(s.slack,q.slack),df:s.df});
 }
 return {key:entry.key,adjust,count:pairs.length,bits,depth,ms:Date.now()-t,counters,stats,top,data,rows};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const ray=fs.readFileSync('d5_crossfit.mjs','utf8');
const use=new Function([pre('d5gc_conic_v8'),pre('d5gc_lift_v8'),pre('d5gc_reverse_v8'),pre('d5gc_quartic_v8'),pre('d5gc_catalog_v8'),ray.slice(ray.indexOf('function dot('),ray.indexOf('\nfunction measure('))].join('\n')+';return matchCatalog')();
const src=read('runs/d5gc_v8_dual.json').inputs[Number(process.argv[2]||2)];
const cases=read('runs/d5gc_v8_family4.json').rows.find(a=>a.screen.key===src.key).screen.rows.map(r=>r[0]);
const cat={...read('glass.json'),...read('runs/r2_qualify.json').frozen_n_and_k};
console.log(JSON.stringify(use(src,cases,cat,Number(process.argv[3]??1))));
