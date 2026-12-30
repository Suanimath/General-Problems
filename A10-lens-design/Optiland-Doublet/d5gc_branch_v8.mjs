/* Probe the real-ray transfer near algebraically admissible rear
   thickness intervals. The sign tests are rigorous for the frozen input
   decimals. Sampling real scores never certifies the whole interval. */
function linearScan(src,glass,goals=null,depth=32,count=48,bits=224){
 const op=binaryBall(bits),M=inverseFactory(op),{r,eq,div,mul,fl,width,bound}=op;
 const z=src.z.map(r),origin=src.glass.map(g=>g.map(r)),L=glass.map(g=>g.map(r));
 const h=M.shape(z,origin),f=h.f,goal=goals?goals.map(r):h.target.slice(2);
 const [a,b]=glass.map(g=>descriptors(g));
 const reverse=a.V>b.V;
 const data=stripData(op,L,goal,h.Zd,f,reverse);
 const proof=stripProof(op,data,depth);
 if(proof.pending||proof.exceptions)throw Error('unresolved exceptional set');
 let stat=makeCounters(),P=pupil(3,8);
 let peakWidth=0,rows=[],bad=[];
 function at(t){
    const G=data.geometry(r(t)),z=G.z.map(fl);
    peakWidth=Math.max(peakWidth,...G.z.map(width));
    let a=trace(z,glass,P,fl(f),false,null,stat);
    if(!a){stat.invalid++;return null}
    let cost=a.loss+5*a.con.reduce((x,v)=>x+Math.min(0,v)**2,0);
    let ok=a.slack>=0&&a.walk>=0;
    return {t,z,score:a.loss,cost,slack:a.slack,walk:a.walk,valid:ok,df:a.df};
 }
 for(let [j,g]of proof.groups.entries()){
   if(!g.core)continue;
   for(let k=0;k<count;k++){
     let s=g.core[0]+(g.core[1]-g.core[0])*(k+.5)/count;
     let t=fl(data.tmin)+s/(1-s);
     try{
       let u=at(t);if(u)rows.push({...u,j});
     }catch(e){bad.push({j,k,t,error:String(e)})}
   }
 }
 let safe=rows.filter(q=>q.valid),best=rows.reduce((a,b)=>!a||b.cost<a.cost?b:a,null);
 let near=[],report=null;
 if(!goals&&glass.every((q,i)=>q.every((a,j)=>a===src.glass[i][j]))){
    const t0=fl(div(mul(10,z[5]),f));
    for(let k of [-1.e-3,-1.e-4,-1.e-5,-1.e-6,0,1.e-6,1.e-5,1.e-4,1.e-3]){
       let z=data.geometry(r(t0+k)).z.map(fl),a=trace(z,glass,pupil(16,64),fl(f),false,null,stat);
       if(a)near.push({k,score:a.loss,slack:a.slack,df:a.df});
    }
 }
 if(best){
   let a=trace(best.z,glass,pupil(16,64),fl(f),false,null,stat);
   if(a)report={score:a.loss,slack:a.slack,walk:a.walk,fc:a.fc,z:[...best.z.slice(0,6),a.df*10,.5,fl(f)-100]};
 }
 return {key:src.key,groups:proof.groups,uncertain:proof.uncertain,cells:proof.total,attempts:count,
         peakWidth,stat,safe:safe.length,bad,best,near,report,rows};
}
function pairedStrip(src,pairs,cat,depth=22,count=8,correct=false){
 let ms=Date.now(),records=[],empty=0,unsafe=0,failed=[],stat=makeCounters();
 let goal=correct?anchorFrame(src,inverseFactory(real())).corrected.slice(2):null;
 for(let ids of pairs){
   try{
     let d=linearScan(src,ids.map(id=>cat[id]),goal,depth,count);
     for(let k in stat)stat[k]+=d.stat[k];
     if(!d.groups.length){empty++;records.push({ids,cells:d.cells,groups:0});continue}
     if(!d.safe)unsafe++;
     let {rows,near,groups,...q}=d;
     records.push({ids,groups:groups.length,regions:groups,...q});
   }catch(e){failed.push({ids,error:String(e)})}
 }
 return {key:src.key,correct,goal,depth,count,n:pairs.length,stat,empty,unsafe,failed,records,ms:Date.now()-ms};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const ray=fs.readFileSync('d5_crossfit.mjs','utf8');
const use=new Function([pre('d5gc_conic_v8'),pre('d5gc_strip_v8'),pre('d5gc_lift_v8'),pre('d5gc_branch_v8'),ray.slice(ray.indexOf('function dot('),ray.indexOf('\nfunction measure('))].join('\n')+';return {linearScan,pairedStrip}')();
const examples=read('runs/d5gc_v8_dual.json').inputs;
if(!process.argv[2]){
 console.log(JSON.stringify(examples.map(a=>use.linearScan(a,a.glass,null,39,96))));
}else{
 const s=read('runs/d5gc_v8_family4.json').rows.find(a=>a.screen.key===examples[Number(process.argv[2])].key);
 const cat={...read('glass.json'),...read('runs/r2_qualify.json').frozen_n_and_k};
 console.log(JSON.stringify(use.pairedStrip(examples[Number(process.argv[2])],s.screen.rows.map(r=>r[0]),cat,22,8,process.argv[3]==='projected')));
}
