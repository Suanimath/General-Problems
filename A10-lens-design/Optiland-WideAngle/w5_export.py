"""Write Optiland format from the standalone physical trace. No optimisation.
Example  python w5_export.py KTp2 s4w5KTraw
The on-disk schema is the already judged s4ash. The four nonfinite constants
are the usual representations of object infinity and plane radii. The judge,
not this writer, decides eligibility.
"""
import json,sys,re,hashlib
from pathlib import Path

def read(src):return json.loads(Path(src).read_bytes())
def export(src,tag):
    assert re.fullmatch('[A-Za-z0-9]+',src) and re.fullmatch('s4w5[A-Za-z0-9]+',tag)
    S=read('runs/w5_'+src+'.json'); trace=read('runs/w5_'+src+'_check.json')
    cat=read('glass.json'); excluded=read('excluded.json')
    bulk=read('runs/bulk_power.json')['known'];a=S['phys'];g=S['glass']
    assert abs(trace['ind256']['base']-S['scoreReference'])<1.e-12
    for k,i in enumerate(g):
        assert i not in excluded
        assert all(abs(x-y)<1.e-11 for x,y in zip(cat[i],S['ns'][k]))
        assert all(abs(x-y)<1.e-11 for x,y in zip(bulk[i],S['al'][k]))
    e=trace['edge'];H=e['heights']
    assert min(e['pair'],e['walk'],e['edge']-1,e['cap'],.02-abs(e['distortion']))>0.
    assert g[2]=='MISC:Rubin-grey' and a[5]==a[6] and a[21]==0.
    data=read('models/s4ash.optiland.json')
    data['name']='Eight element wide-angle objective '+tag
    data['aperture']['value']=2*a[32]
    surf=data['surface_group']['surfaces'];assert len(surf)==17
    z=0.
    for i,s in enumerate(surf[1:-1]):
        j=i+int(i>=5)
        assert s['is_stop']==(i==5)
        s['geometry']['cs']['z']=z;s['geometry']['radius']=1/a[j]
        s['thickness']=a[j+16];z+=a[j+16]
        s['aperture']['r_max']=a[32] if i==5 else H[j]*(1+1.e-5)+.000120
        mat=s['material_post']
        if j%2==0:
            assert mat['type']=='Material'
            c,n=g[j//2].split(':',1)
            path=c.lower() if c!='MISC' else 'misc/soda-lime'
            mat.update(catalog=c,name=n,filename=f'optiland/database/data-nk/glass/{path}/{n}.yml')
        else:assert mat['type']=='IdealMaterial'
    surf[-1]['geometry']['cs']['z']=z
    p=Path('models')/(tag+'.optiland.json');raw=json.dumps(data,indent=2).encode()
    if p.exists():assert p.read_bytes()==raw
    else:p.write_bytes(raw)
    print(p,hashlib.sha256(raw).hexdigest(),z)
if __name__=='__main__':export(*sys.argv[1:])
