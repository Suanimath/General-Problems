// Reproduce one domain test at a time. The report below lists the exact
// source files and command arguments, excluding exploratory budget runs.
function domainSeries(paths,read,limit=.004300572892958893){
 const examples=read('runs/d5gc_v8_dual.json').inputs;
 const scores=read('runs/d5gc_target.json');
 const ensure=(b,why)=>{if(!b)throw Error(why)};
 const modeName=v=>v===-1?'m1':'p'+v;
 const rows=examples.map((a,j)=>{
    const y=scores.find(z=>z.key===a.key),S=y.base.reduce((x,y)=>x+y)/1200;
    const m=y.target['1.0'].predicted,b=Math.sqrt((limit-m)/(S-m));
    ensure(y.target['1.0'].change.every((v,i)=>v===a.change[i]),'direction');
    const intervals=[],cases=[];
    for(let half=0;half<2;half++){
       let range=null,split=null;
       for(let mode of [0,1,-1]){
          const tag=half?'sup':mode===0?'core':'final';
          const name='runs/d5gc_v8_domain3_'+tag+'_'+j+'_'+modeName(mode)+'.json';
          const q=read(name),s=q.partition?q.partition.slice(2):[.00625,.00625];
          ensure(q.mode===mode&&q.key===a.key&&q.bits===300&&q.aligned,'case');
          ensure(q.hitquota===0&&q.pending===0&&q.exceptions===0&&q.admissible===0,'unresolved '+name);
          ensure(q.cells===2*Object.values(q.why).reduce((x,y)=>x+y,0)-1,'count');
          if(q.partition){
             ensure(half&&q.partition[0]===q.adj[0]&&q.partition[1]===q.adj[1],'continuity');
             ensure(q.range[0]===0&&q.range[1]===1,'angle');
             if(mode)ensure(q.slopeCertificate.length===5&&q.slopeCertificate.every(b=>BigInt(b[1])<0n),'slope');
          }else{
             ensure(!half&&q.range[0]===(mode?.00625:0)&&q.range[1]===(mode?1:.00625),'constant cover');
          }
          if(range)ensure(range.every((u,i)=>q.adj[i]===u)&&split.every((u,i)=>s[i]===u),'interval cover');
          range=q.adj;split=s;
          const operands=[j,...q.adj,mode,1,+q.endpoint,+q.apex,q.budget,q.depth,...(q.partition?s:q.range),+!!q.partition,q.algorithm,+!!q.rim];
          const args=['d5gc_domain3_v8.mjs',...operands].join(' ');
          cases.push({name,cells:q.cells,ms:q.ms,replay:q.replay,why:q.why,args,half,mode});
          paths.push(name);
       }
       intervals.push({range,split});
    }
    ensure(intervals[0].range[1]===1&&intervals[1].range[0]===1,'midpoint');
    const lo=intervals[0].range[0],hi=intervals[1].range[1];
    ensure(j===2||lo<1-b&&hi>1+b,'target cover');
    const visits=cases.reduce((x,y)=>x+y.cells,0);
    return {key:a.key,S,m,contact:[1-b,1+b],lo,hi,intervals,boundary_scores:[lo,hi].map(t=>m+(S-m)*(t-1)**2),
       visits,replays:cases.reduce((x,y)=>x+y.replay,0),ms:cases.reduce((x,y)=>x+y.ms,0),cases};
 });
 return {subject:'Continuous scale for the original-pair linearized color and common-plane correction. Full front tangent stop. No claim on nonlinear minima.',limit,rows};
}
// NODE_ENTRY
import fs from 'node:fs';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const paths=[];
const report=domainSeries(paths,read);
if(process.argv[2]===undefined){
 console.log(JSON.stringify(report,null,2));
}else{
 const p=paths[Number(process.argv[2])],row=read(p);
 const s=read('runs/d5gc_v8_dual.json').inputs.find(z=>z.key===row.key);
 const pre=name=>fs.readFileSync(name+'.mjs','utf8').split('// NODE_ENTRY')[0];
 const f=new Function(['conic','reverse','lift','blowup','domain','domain3','gap','farkas'].map(k=>pre('d5gc_'+k+'_v8')).join('\n')+';return tensorTrial')();
 const q=f({...s,focusAligned:row.aligned,apex:row.apex,rim:row.rim,endpoint:row.endpoint,partition:row.partition},
    row.adj,row.mode,row.range,row.bits,row.depth,row.budget,row.algorithm);
 if(q.admissible||q.pending||q.exceptions||q.hitquota||q.cells!==row.cells)throw Error('recheck failed '+p);
 console.log(JSON.stringify(q));
}
