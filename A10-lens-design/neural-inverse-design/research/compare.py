from pathlib import Path
import json,numpy as np
out=Path(__file__).parent/'results'
def read(d,name):
    return json.loads((out/d/name).read_text())
j=[]
for d in ['D04','D03']:
    replay=read(d,'archive.replay.json')
    assert max(r['error'] for r in replay)<1e-8
    j.append([r['loss'] for r in (replay[1:] if d=='D04' else replay[2::2])])
def show(label,x):
    a,b=np.array(x)
    print(label,'native,chart medians',np.median(a),np.median(b),'native-chart paired median',np.median(a-b),'chart lower',sum(b<a))
show('J',j)
p=[[read('D04',f'{i}.json'),read('D03',f'{i}.json')['1']] for i in range(201,231)]
print('native calls',min(len(a['history']) for a,b in p),max(len(a['history']) for a,b in p))
show('seconds',np.array([[r['seconds'] for r in z] for z in p]).T)
for n in ['100','200']:
    for k in ['mean_um','worst_um','mean_area']:
        show(n+' '+k,np.array([[r['dense'][n][k] for r in z] for z in p]).T)
