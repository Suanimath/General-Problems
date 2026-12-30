/* Side-by-side real-ray test of the three quadratic coordinate systems.
   V8-only exploratory data. Equal target lists and final iteration ceilings.
   Actual traced work and elapsed time are kept separately by method. */
function familyOptions(a,g,mode,anneal,stats){
 const op=real(),M=inverseFactory(op),U=powerChart(op);
 let z=matched(a,g),s=M.shape(z,g);
 function observables(t,which){
   let spec=which||t.target,p=t.target[0],q=t.target[1];
   let P=p*(1-t.xy[0])+q*(1-t.xy[1]);
   if(mode==='Q')return spec;
   if(mode==='L')return [t.c[3],t.Zd,...spec.slice(2)];
   return [...(mode==='U'?t.xy:[P,t.Zd]),...spec.slice(2)];
 }
 let out=[{family:'raw',code:0,z:a.z.slice()},{family:'d',code:0,z}];
 if(mode==='D')return out;
 let at=observables(s);
 for(let [family,goal]of [['same',a.target],['projected',a.corrected]]){
   const ref=observables(a,goal);
   for(let weight of anneal){
      let spec=at.map((x,i)=>x+weight*(ref[i]-x)),roots=[];
      if(mode==='Q'){
         const S=M.field(g,spec),free=S.preferX;
         roots=S.roots(free).map(x=>S.geometry(x,free,a.f).z);
      }else if(mode==='U'){
         const S=U.system(g,spec);
         roots=S.roots().map(x=>S.geometry(x,a.f).z);
      }else if(mode==='W'){
         const S=skewSection(op,g,spec.slice(2),spec[0],spec[1]);
         roots=realRoots(S.coefficients()).map(y=>S.geometry(y,a.f).z);
      }else if(mode==='L'){
         roots=[solveSurface(op,g,spec.slice(2),spec[1],spec[0],a.f).z];
      }else throw Error(mode);
      stats.equations++;stats.real+=roots.length;
      for(let v of roots){
        if(!v.every(Number.isFinite))continue;
        let r=M.shape(v,g),actual=observables(r),err=Math.max(...actual.map((x,j)=>Math.abs(x-spec[j])/(1+Math.abs(spec[j]))));
        if(!(err<1.e-8))continue;
        stats.closed++;
        if(!(r.target[0]<0&&r.target[1]>0&&v[0]>=0&&v[0]<15&&v[3]>=.2&&v[5]>=.2&&v[4]>=0&&r.Zd>.1))continue;
        if(Math.max(...v.slice(3,6))>90||Math.max(...r.c.map(Math.abs))>22)continue;
        if(Math.max(...v.slice(0,6).map((k,j)=>Math.abs(k-z[j])/(1+Math.abs(k))))<1.e-8)continue;
        stats.physical++;
        out.push({family,code:weight,z:v,residual:err});
      }
   }
 }
 return out;
}
function familyScreen(source,data,names,size=4,mode='U',anneal=[1,1/4,1/32,1/256]){
 const start=Date.now(),a=anchorFrame(source,inverseFactory(real())),groups=sampleGroup(data,names,a,size);
 const stat=makeCounters(),stats={equations:0,real:0,closed:0,physical:0},P=pupil(2,6);
 const rows=[],choices={},available=[];
 for(let i of groups[0])for(let j of groups[1]){
    if(i===a.ids[0]&&j===a.ids[1])continue;
    let ids=[i,j],g=ids.map(id=>data[id]);
    if(!(descriptors(g[0]).V<descriptors(g[1]).V))throw Error('dispersion order');
    let ops=familyOptions(a,g,mode,anneal,stats);
    let bb=null,qq=null,trial=null;
    for(let w of ops){
       const s=trace(w.z,g,P,a.f,false,null,stat);
       if(!s){stat.invalid++;continue}
       let cost=s.loss+5*s.con.reduce((r,z)=>r+Math.min(0,z)**2,0);
       if(!Number.isFinite(cost))continue;
       let row={...w,cost,loss:s.loss,slack:s.slack};
       if(!w.code){if(!bb||cost<bb.cost)bb=row}
       else if(!qq||cost<qq.cost)qq=row;
       if(!trial||cost<trial.cost)trial=row;
    }
    if(!trial)continue;
    rows.push({ids,bb,qq,trial,changed:trial.code!==0});
    choices[trial.family]=(choices[trial.family]||0)+1;
 }
 rows.sort((a,b)=>a.trial.cost-b.trial.cost);
 return {key:a.key,mode,groups,anneal,stat,stats,choices,rows,ms:Date.now()-start};
}
function follow(screen,cat,count=4,iterations=[10,8,5]){
 const chosen=screen.rows.filter(d=>d.changed&&d.bb).slice(0,count),rows=[];
 for(let x of chosen)for(let mode of ['bb','trial'])rows.push(corrected(x,null,cat,mode,iterations));
 return {key:screen.key,mode:screen.mode,count,iterations,rows};
}
function summarize(s){
 return {...s,columns:['ids','best_raw_or_d','best_lift','selected_family','weight'],
     rows:s.rows.map(r=>[r.ids,r.bb?.cost,r.qq?.cost,r.trial.family,r.trial.code])};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
const cat={...read('glass.json'),...read('runs/r2_qualify.json').frozen_n_and_k};
const ids=Object.keys(cat),names=read('runs/d5gc_source.json').catalog.indices.map(i=>ids[i]);
const rays=fs.readFileSync('d5_crossfit.mjs','utf8');
const apply=new Function([pre('d5gc_conic_v8'),pre('d5gc_lift_v8'),pre('d5gc_dual_v8'),pre('d5gc_surface_v8'),pre('d5gc_section_v8'),pre('d5gc_linear_v8'),rays.slice(rays.indexOf('function dot('),rays.indexOf('\nfunction measure(')),pre('d5gc_family_v8')].join('\n')+';return {familyScreen,summarize,follow}')();
const x=read('runs/d5gc_v8_dual.json').inputs[Number(process.argv[2]||2)];
const s=apply.familyScreen(x,cat,names,Number(process.argv[4]||4),process.argv[3]||'U');
console.log(JSON.stringify({screen:apply.summarize(s),follow:apply.follow(s,cat)}));
