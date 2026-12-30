// Replay the winning path using the stored parent states rather than
// propagating processor-specific finite-difference noise through all stages.
// Run with node w5_route.mjs --transport
import * as first from './w5_rotation.mjs';
import * as second from './w5_triple.mjs';
import {evaluate} from './w5_standalone.mjs';
import fs from 'node:fs';
let T=first.inputs(),cat=first.materialBasis(T);
function parent(name){
 if(name==='moon')return first.table('moon');
 let json=name.startsWith('A.')?'A':name.startsWith('B.')?'B':name.startsWith('C.')?'C':null;
 if(!json)return first.table(name);
 let q=JSON.parse(fs.readFileSync('runs/w5_rotation'+json+'.json','utf8'))[name.slice(2)];
 return {...q.state,phys:q.out.detail.phys};
}
function run(plan){
 let {root,pair,third,fix={},ridge=2e-7,index=0,ret=9,n=17,sp=[],title}=plan;
 let S=parent(root),u=second.sample(T,S,[1,3,4,5,6],1),p;
 if(third!==undefined)p=second.triple(u,T,cat,fix,pair,third,ridge,.002885,47,5,135,62);
 else p=second.paired(u,T,cat,fix,pair,ridge,7,126);
 let q=p.top[index],slots={...p.lock};
 p.free.forEach((k,i)=>slots[k]=q.ids[i]);
 let t=first.retreat(T,u,q.d,slots,first.moment(5,7,.8),ret,2e-7,1,.5,1);
 let M=t.S,results=[];
 for(let [method,steps,lm,cap]of [[first,n,4e-7,.34],...sp.map(s=>[second,...s])]){
    let r=method.design(M,method.moment(7,9,.8),method.bendZ(M.phys),steps,lm,cap,[6,8],1);
    M={...M,phys:r.detail.phys};results.push(r);
 }
 return {title,slots,index,price:q.primal,geometry:q.d,stats:u.book,t,results,physical:M,score256:evaluate(M,256).base};
}

const plan=[
 {title:'KP2',root:'KI4',pair:[3,5],third:1,fix:{6:'OHARA:L-BBH2'},ridge:2.4e-7,ret:12,n:18},
 {title:'KTp2',root:'C.KP2',pair:[1,3]},
 {title:'KWp3',root:'KTp2',pair:[1,3],n:16,sp:[[16,6e-7,.23]]},
];
export {plan,run};
if(process.argv[1]?.endsWith("w5_route.mjs")){
 if(!process.argv.includes('--transport'))throw Error('select --transport');
 for(let p of plan)console.log(JSON.stringify(run(p)));
}

