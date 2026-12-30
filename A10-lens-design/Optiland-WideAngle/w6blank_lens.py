"""Build a lens with chosen non-stop radial allowances. Only write it on
a successful, independent audit of the resulting encoded lens file.
Does not modify or override any optical evaluator.
"""
from pathlib import Path
import argparse,json
from w6blank import PROFILES
from w6audit import Engine,check,to_device,retrieve,read,cp,pulse
def main(a):
    check(not a.export.exists() and a.export.name.endswith('.optiland.json'),'use a new native path')
    check(not a.out.exists(),'new audit file required')
    src=read(a.src)
    engine=Engine(fft_check=a.fft_check)
    wide=json.loads(engine.make_lens(src,a.export.name.removesuffix('.optiland.json')))
    items=[s for s in wide['surface_group']['surfaces'][1:-1] if not s['is_stop']]
    old=to_device([s['aperture']['r_max'] for s in items])
    scale,floor=PROFILES[a.mode]
    height=(old-.000120)/1.000010
    trimmed=height*float(scale)+float(floor)
    check(cp.all((trimmed>height)&(trimmed<=old)).item(),'invalid allowance')
    for row,q in zip(items,retrieve(trimmed),strict=True):row['aperture']['r_max']=q
    pulse()
    # The native Optiland lens, like the stock s4ash template, carries
    # infinite object distance and infinite radii for planes.
    check(cp.all(cp.isfinite(trimmed)).item(),'nonfinite physical radius')
    raw=(json.dumps(wide,indent=2)+'\n').encode()
    audit=engine.audit(json.loads(raw),False,True,a.compare)
    audit.update(input=str(a.src),exported=None,aperture_mode=a.mode,
        min_extra_mm=retrieve(cp.min(trimmed-height).reshape(1))[0])
    print('W6 blank',audit['independent_pass_with_fine_distortion'],audit['grid256']['score'],
          audit['grid512']['score'],audit['mechanical'],flush=True)
    if audit['independent_pass_with_fine_distortion']:
        with a.export.open('xb') as stream:stream.write(raw)
        check(a.export.read_bytes()==raw,'disk bytes changed')
        audit['exported']=str(a.export)
    with a.out.open('x') as f:json.dump(audit,f,indent=1,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['trim','fine'])
    p.add_argument('src',type=Path)
    p.add_argument('--compare',type=Path,action='append',default=[])
    p.add_argument('--fft-check',action='store_true')
    p.add_argument('--export',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
