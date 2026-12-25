"""Rebuild the 3e prescription from the physical surface table in Optiland."""
from official import score,check_version
from shared import *
from time import perf_counter
from argparse import ArgumentParser

def check(output,key,q,g,spec,expected):
    dest=output/(key+'.json')
    report=score(q,g,spec)
    report['delta']=report['J']-expected
    report['version']=VERSION
    save(dest,report)
    require(report['inside'] and abs(report['delta'])<1.e-8*max(1.,expected),'replay')
    print(key,report['J'],report['rms_um'],report['efl'],report['delta'],flush=True)
def run(file=None):
    check_version()
    if file is None:
        a=read(DATA/'J03/nearest_3_260.json')
        out=DATA/'J03/replay'
        guard=Guard(out)
        for name,u in a['methods'].items():
            check(out,name,u['q'],a['glasses'],BASE_SPEC,u['J'])
            guard.tick(1,2)
    else:
        folder=file.parent/'replay'
        items=read(file)
        guard=Guard(folder)
        for j,(key,v) in enumerate(items.items()):
            out=folder/(key+'.json')
            if out.exists():
                z=read(out)
                require(z['q']==v['q'] and z['glasses']==v['glasses'] and abs(v['J']-z['J'])<1.e-8,'stale output')
            else:check(folder,key,v['q'],v['glasses'],v.get('spec',BASE_SPEC),v['J'])
            guard.tick(j+1,len(items))
if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('file',type=Path,nargs='?')
    run(a.parse_args().file)
