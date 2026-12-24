"""Measure the effect of the upstream Newton iteration cap without changing the benchmark."""
import json,sys
import numpy as np
from pathlib import Path
from verify import score
p=Path(sys.argv[1])
data=json.loads(p.read_text())
ref=np.array(data['history'][0]['lens'])
result=[]
for i,row in enumerate(data['history']+data['pool']):
    a=np.array(row['lens'])
    base=score(a,ref)
    if abs(base['loss']-row['loss'])<=1e-7:
        continue
    limited=score(a,ref,True)
    removed=[x['count']-y['count'] for x,y in zip(base['fields'],limited['fields'])]
    result.append(dict(index=i,recorded=row['loss'],analytic=base['loss'],limited=limited['loss'],
                       residual=abs(limited['loss']-row['loss']),removed=removed))
p.with_suffix('.diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print('alerts',len(result),'residual > 1e-7',sum(r['residual']>1e-7 for r in result))
