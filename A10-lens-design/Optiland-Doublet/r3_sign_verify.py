"""Verify profile qualification and observe the surface signs after correction."""
from r3_outcome import *


def run(tag='r3sign',source='r3g6full'):
    q=json.loads(Path('runs/'+tag+'.json').read_text())
    p=np.load('models/'+tag+'.npz')
    s=np.load('models/'+source+'_seeds.npz')
    rows=[]
    for k,r in enumerate(q):
        w=p['z'][k];i=p['i'];loc=p['start']
        assert np.array_equal(s['i'][loc],i)
        assert all(sign(a,b)=='+-+-' for a,b in zip(s['z'][loc],i))
        use=(p['v'][k]<=0.)&(p['rms'][k]<900.)
        kept=np.array([sign(a,b)=='+-+-' for a,b in zip(w,i)])
        assert int(sum(use))==r['eligible_native'] and int(sum(kept&use))==r['eligible_same_sign']
        if r['label']=='restricted':use&=kept
        avail=np.flatnonzero(use)
        if not len(avail):continue
        j=r['best']
        assert avail[np.argmin(p['rms'][k,avail])]==j
        z=w[j]
        result=certify(tag+str(k),z,i[j],p['s'][j])
        rows.append(dict(arm=r['label'],seed=int(loc[j]),result=result))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['arm'],r['result']['signature'],r['result']['score'])


if __name__=='__main__':run(*sys.argv[1:])
