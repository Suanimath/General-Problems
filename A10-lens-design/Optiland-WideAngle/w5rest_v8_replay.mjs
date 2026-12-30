// Run from Optiland-WideAngle under the resource guard. Replays exactly
// one step, emitting JSON to stdout. Parent input files are read only.
import {readFileSync} from 'node:fs';
import {gen,run,probe,rearrange,build47,search47} from './w5rest_v8.mjs';
const read=f=>JSON.parse(readFileSync(f,'utf8'));
const record=name=>read('w5rest_runs/'+name+'.json');
const data=record('v8_inputs'),ab=read('runs/bulk_power.json').known;
const excluded=read('excluded.json');
const C=Object.fromEntries(Object.entries(read('glass.json')).filter(([k])=>ab[k]&&!(k in excluded)).map(([k,n])=>[k,[n,ab[k]]]));
const [stage='v8initial',tag='inverse']=process.argv.slice(2);
let output;
if(stage==='v8initial')output=probe(gen(data,tag),5,6);
else if(stage==='kw47a')output=search47(data,C,'KWp3',140000,314,240,{});
else if(stage==='kwp0_KWp3'||stage==='kwp0_carry'||stage==='kwregen0'||stage==='kwregen1'){
  const s=record(stage).settings;
  output=rearrange(data,C,s.parent,s.N,s.seed,s.steps,s.match);
}else if(/^v8g[1-4]$/.test(stage)||/^kw47ar[12]$/.test(stage)){
  let r=record(stage)[tag],S;
  if(stage==='v8g1')S=gen(data,tag);
  else if(stage==='kw47ar1')S=build47(data,C,'KWp3',record('kw47a').top[Number(tag.split('s').at(-1))].b);
  else S=record(stage.slice(0,-1)+(Number(stage.at(-1))-1))[tag].S;
  output=run(S,r.stage);
}else if(['v8gp1','v8gp2','v8gp4','kw47ap1','kw47ap2'].includes(stage)){
  const p=stage.replace('gp','g').replace('ap','ar');
  output=stage==='v8gp4'?probe(record(p)[tag].S,7,9,.125):probe(record(p)[tag].S,6,8);
}else throw Error('unknown stage');
process.stdout.write(JSON.stringify(output)+'\n');

