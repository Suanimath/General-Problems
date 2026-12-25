"""J05. Validate the actual 3e catalog at all three wavelengths, including
extinction. A material with a finite n() can still give a NaN merit."""
from official import *

def audit():
    check_version()
    root=DATA/'J05';guard=Guard(root)
    t=catalog()
    out=root/'audit.json'
    checked=read(out) if out.exists() else {}
    for i,(g,z) in enumerate(t.items()):
        if g in checked:continue
        valid=True;why=None;kw=None
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            try:
                mat=Material(g)
                n=[scalar(mat.n(w)) for w in WAVES]
                require(np.allclose(n,z['n'],rtol=1e-14,atol=1e-14),'stale n')
                file=Path(mat._retrieve_file()[0])
                require(hashlib.sha256(file.read_bytes()).hexdigest()==z['sha256'],'catalog change')
                kv=[scalar(mat.k(w)) for w in WAVES]
                require(np.isfinite(kv).all(),'nonfinite extinction')
                kw=kv
                require(min(n)>1.4 and ('ohara' in z['source'] or 'schott' in z['source']),'not resolved as optical glass or crystal')
            except (ArithmeticError,ValueError) as e:
                valid=False;why=str(e)
                print(g,why,flush=True)
        checked[g]=dict(valid=valid,reason=why,k=kw,warnings=[w.category.__name__ for w in rec])
        if (i+1)%20==0:save(out,checked)
        guard.tick(i+1,len(t)+1)
    save(out,checked)
    good=[g for g in t if checked[g]['valid']]
    print('valid',len(good),'out of',len(t),flush=True)
    save(root/'eligible.json',good)
    guard.tick(len(t)+1,len(t)+1,True)
if __name__=='__main__':audit()

