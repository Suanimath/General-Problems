"""Catalogue alternatives around a feasible or relaxed configuration."""
from s4_lagrange import *
import sys
def scan(src):
    if Path('models/'+src+'.npz').exists():
        d=np.load('models/'+src+'.npz')
        key=json.load(open('runs/'+src+'.json'))['key']
        job,x=setup(key,X=d['x'],I=d['I'])
    else:job,x=setup(src)
    valid=known[np.max(alpha[known],axis=1)<.02]
    print(src,flush=True)
    for k,ref in enumerate(x[35:59].reshape(-1,3)):
        if job.I[k]==grey:continue
        delta=coords[valid]-ref
        n=np.linalg.norm(delta,axis=1)
        print(k+1,np.round(ref,4),names[job.I[k]],np.round(coords[job.I[k]],4),flush=True)
        for i in np.argsort(n)[:7]:
            j=valid[i];print(' ',names[j],round(n[i],4),np.round(delta[i],4),np.round(alpha[j],5),flush=True)
if __name__=='__main__':
    for src in sys.argv[1:]:scan(src)

