"""Independently classify catalogue omissions from the transmission study.
Positive attenuation is still the primary set. Zero and absent data are
distinguished. Negative extinction is never used to improve a candidate.
"""
import json,hashlib,re,sys
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes())
def scope(root):
    root=Path(root)
    b=read('runs/bulk_power.json')
    out={'positive':len(b['known']),'zero':{},'absent':{},'reject':{}}
    for k in b['missing']:
        a,x=k.split(':',1);matches=list((root/a.lower()).rglob(x+'.yml'))
        assert len(matches)==1
        p=matches[0];raw=p.read_text()
        label='absent'
        assert 'tabulated nk' not in raw
        if 'tabulated k' in raw:
            q=[tuple(map(float,l.split()))for l in raw.split('tabulated k')[1].splitlines()
                    if re.fullmatch(r'\s*[.0-9]+\s+[-.0-9+Ee]+\s*',l)]
            assert q and min(q)[0]<.486 and max(q)[0]>.657
            label='zero' if all(v==0 for _,v in q) else 'reject'
        out[label][k]=[str(p.relative_to(root)),hashlib.sha256(p.read_bytes()).hexdigest()]
    assert sorted(out['reject'])==['HIKARI:LAK09','HIKARI:SK2']
    out['additional_index_only']=read('../Optiland-RMS/round3/runs/q4_catalog.json')['new']
    print({k:len(v)if type(v)==dict else v for k,v in out.items()})
    Path('runs/w5_scope.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':scope(sys.argv[1])

