"""Read published Siew catalogues in memory via the unmodified zmxtools library.

The original glass data remain in the authors' published archive and are not
redistributed in the derived measurements. Only Schott formula 1 is needed.
"""
from pathlib import Path
from hashlib import sha256
import math,sys,json
from functools import lru_cache
BASE=Path('../../L04/restore50/new_repro').resolve()
ROOT=BASE/'.work'
KEYS=('start','finish','optimized')
digest=lambda path:sha256(path.read_bytes()).hexdigest()
def read_tables():
    wheel=ROOT/'zmxtools.whl'
    assert digest(wheel)=='bc4f63e986bc22315c0dac1f34064dbdcf8f44fb401b03e2b6ca5c6318c4bea9'
    sys.path.insert(0,str(wheel))
    from zmxtools.zar import read
    evidence=json.loads((BASE/'runs/siew_archives.json').read_text())
    assert len(evidence)==3
    for row in evidence:
        assert row['same_ZMX_binary']
        assert row['inner']['CDGM.AGF']==evidence[0]['inner']['CDGM.AGF']
        assert row['inner']['CDGM2006REV000.AGF']==evidence[0]['inner']['CDGM2006REV000.AGF']
        assert digest(ROOT/'siew'/row['file'])==row['sha256']
    agfs={x.file_name:x.unpacked_contents for x in read(ROOT/'siew/start.zar') if x.file_name.endswith('.AGF')}
    out={}
    provenance={}
    for key in ('CDGM.AGF','CDGM2006REV000.AGF'):
        assert sha256(agfs[key]).hexdigest()==evidence[0]['inner'][key]
        for record in agfs[key].decode('latin1').splitlines():
            t=record.split()
            if not t:continue
            if t[0]=='NM':
                name='CDGM:'+t[1]
                formula=int(t[2])
            elif t[0]=='CD' and formula==1 and name not in out:
                coeff=list(map(float,t[1:7]))
                assert len(coeff)==6
                out[name]=[math.sqrt(sum(b*l**p for b,p in zip(coeff,[0,2,-2,-4,-6,-8])))
                    for l in (.4861327,.5875618,.6562725)]
                provenance[name]=key
    return out,provenance
def text_results(key):
    path=ROOT/'siew'/(key+'.txt')
    meta=next(t for t in json.loads((BASE/'runs/siew_text.json').read_text()) if t['local']==path.name)
    assert digest(path)==meta['sha256']
    text=path.read_bytes().decode('utf16').splitlines()
    vals=[float(s.split(':')[-1].split()[0]) for s in text if 'Effective Focal Length' in s or 'Entrance Pupil' in s]
    assert len(vals)==4 and vals[0]==vals[1]
    return dict(efl_mm=vals[0],epd_mm=vals[2],ep_z_mm=vals[3],doi=meta['doi'])

