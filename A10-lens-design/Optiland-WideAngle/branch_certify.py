"""Re-evaluate exterior bevel slopes without changing a single optical variable."""
import json, sys, hashlib
from pathlib import Path
from branch_cone import certificate

def run(key):
 assert key.startswith('branch_')
 w=certificate(key)
 p=Path('runs/'+key+'_envelope.json')
 if not p.exists():return
 data=json.loads(p.read_text());checks=data['checks']
 assert data['slot']==3
 data['bevel_slopes']=w['bevel_slopes']
 data['shape_sha256']=hashlib.sha256(Path('models/'+key+'.json').read_bytes()).hexdigest()
 data['candidate']=bool(data['slack']>-1.e-6 and checks['air']>.05 and checks['max_d']<.02 and checks['minL']>0.
   and checks['ttl']<80. and checks['edge']>1 and checks['center']>2 and min(w['previous_lower_bound'],w['next_lower_bound'])>.02)
 print(key,'new holder',w['bevel_slopes'],'candidate',data['candidate'],flush=True)
 p.write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':
 for key in sys.argv[1:]:run(key)
