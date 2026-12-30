/* Keep target axial/lateral color differences while varying a common
   sensor-row intercept. The shift is never applied to the competition
   score. Physical candidates are re-traced at one common real sensor. */
function sweepReverse(src,glass,cases,bits=224,depth=78){
 const t0=Date.now(),rows=[],status={},counts=makeCounters(),P=pupil(3,8),f=100+src.z[8];
 const collected=[];
 function count(name){status[name]=(status[name]||0)+1}
 for(let [adjust,k,da,dd]of cases){
   try{
     let s=reverseTrial(src,glass,adjust,k,bits,depth,false,[da,dd]);
     const data={params:[adjust,k,da,dd],db:s.beta_shift,roots:s.branches.length,passing:0};
     count('cases');
     for(let row of s.branches){
       count('roots');
       if(!row.unique){count('multiple');continue}
       if(row.failures.length){
         for(let flag of row.failures)count(flag);
         continue;
       }
       data.passing++;count('paraxial');
       let a=trace(row.z,glass,P,f,false,null,counts);
       if(!a){count('miss');counts.invalid++;continue}
       const cost=a.loss+5*a.con.reduce((v,h)=>v+Math.min(0,h)**2,0);
       if(a.slack>=0&&a.walk>=0)count('safe');
       collected.push({params:data.params,z:row.z,original_df:row.z[6]*.1,df:a.df,cost,loss:a.loss,
           slack:a.slack,walk:a.walk,fc:a.fc,uncertainty:row.width});
     }
     rows.push(data);
   }catch(e){count('unclassified');rows.push({params:[adjust,k,da,dd],error:String(e)})}
 }
 collected.sort((a,b)=>a.cost-b.cost);
 let top=collected.slice(0,4).map(x=>{
    const t=trace(x.z,glass,pupil(16,64),f,false,null,counts);
    if(!t)return x;
    const fixed=trace(x.z,glass,pupil(16,64),f,false,x.original_df,counts);
    return {...x,full:t.loss,fixed_plane:fixed?.loss,final_min:t.slack,final_df:t.df};
 });
 return {key:src.key,n:cases.length,bits,depth,status,counts,rows,collected,top,ms:Date.now()-t0};
}
function sweeps(channel='D',change=1){
 let values=channel==='shape'?[.2,.4,.6,.8,.9,.95,1,1.05,1.1,1.2,1.4,1.6,2,2.5,3]
  :[-1,-.5,-.25,-.12,-.06,-.03,-.01,0,.01,.03,.06,.12,.25,.5,1.];
 return values.map(x=>[change,channel==='shape'?x:1,channel==='A'?x*.001:0,channel==='D'?x:0]);
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const ray=fs.readFileSync('d5_crossfit.mjs','utf8');
const use=new Function([pre('d5gc_conic_v8'),pre('d5gc_lift_v8'),pre('d5gc_reverse_v8'),pre('d5gc_quartic_v8'),pre('d5gc_sweep_v8'),ray.slice(ray.indexOf('function dot('),ray.indexOf('\nfunction measure('))].join('\n')+';return {sweepReverse,sweeps}')();
const examples=read('runs/d5gc_v8_dual.json').inputs;
const channel=process.argv[2]||'D',adjust=Number(process.argv[3]||1);
console.log(JSON.stringify(examples.map(a=>use.sweepReverse(a,a.glass,use.sweeps(channel,adjust)))));
