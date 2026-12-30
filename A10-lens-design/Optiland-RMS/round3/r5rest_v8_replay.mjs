// Invoke from Optiland-RMS/round3 under the single-core resource guard.
// Runs one paired seed and one method per invocation. No GPU or external data.
import {execFileSync} from 'node:child_process';
import {trial,probe} from './r5rest_v8.mjs';
const data=JSON.parse(execFileSync('python3',['r5rest_inputs.py'],{encoding:'utf8'}));
const [mode='probe',key='f4n1',seed='31']=process.argv.slice(2);
if(!data.anchors[key])throw Error('unknown starting point');
if(!['probe','frozen','restore','profile','petz'].includes(mode))throw Error('mode');
const result=mode==='probe'?probe(data.anchors[key],16,32,true,true):
 trial(data,key,+seed,mode,120,5,0,16_000_000);
process.stdout.write(JSON.stringify(result)+'\n');

