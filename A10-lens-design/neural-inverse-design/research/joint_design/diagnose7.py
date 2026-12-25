"""Post-hoc countercheck of J07, never an optimization step."""
from relax import *

def run():
    root=DATA/'J07'
    guard=Guard(root)
    rows={}
    qr={}
    for i,f in enumerate(sorted(root.glob('trial_*.json'))):
        t=read(f);g=t['glasses'];v=t['rounded'];r=f.stem
        if 'J' not in v:continue
        rows[r]=dict(q=v['q'],glasses=g,J=v['J'])
        v=dense(np.array(v['z'][:25]),g,nr=9,nt=28,nh=19)
        summary(r,v)
        qr[r]=v
        guard.tick(i+1,8)
    save(root/'candidates.json',rows);save(root/'quality.json',qr)
    guard.tick(8,8,True)
if __name__=='__main__':run()

