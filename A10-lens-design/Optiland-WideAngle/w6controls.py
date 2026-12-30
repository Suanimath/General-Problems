"""Run independent CUDA replay of the two W6 starting designs."""
from pathlib import Path
import json
import argparse
from w6audit import Engine,read
from w6gpu import save,pulse

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--no-fft',action='store_true')
    p.add_argument('--roundtrip',action='store_true')
    a=p.parse_args()
    engine=Engine(fft_check=not a.no_fft)
    inputs=[('kwdense','models/s4w5KWraw.optiland.json','runs/w5_KWp3_check.json'),
            ('ashdense','models/s4ash.optiland.json','models/s4ash.report.json')]
    if a.roundtrip:
        inputs.append(('kwround','runs/w5_KWp3.json','runs/w5_KWp3_check.json'))
    for name,path,reference in inputs:
        dest=Path('runs/w6audit_'+name+('_direct' if a.no_fft else '')+'.json')
        if dest.is_file():
            print('retained',dest,flush=True)
            continue
        v=read(path)
        if 'phys' in v:v=json.loads(engine.make_lens(v,name))
        res=engine.audit(v,False,True,[reference])
        res['input']=path
        if not res['independent_pass']:
            res=json.loads(json.dumps(res),parse_constant=lambda _:None)
        save(dest,res)
        print(name,res['independent_pass_with_fine_distortion'],
              (res['grid256'] or {}).get('score'),(res['grid512'] or {}).get('score'),res['rays'],
              res.get('comparisons'),res['cufft_crosscheck'],flush=True)
        pulse(force=True)

if __name__=='__main__':main()
