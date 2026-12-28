"""Correct local KKT predictions on the ray manifold, then optimize phase."""
from x4trial import test, np, json, sys, Path, os

def convert(source,tag):
    assert tag.startswith('x4')
    p=np.load('models/'+source+'.npz')
    if Path('models/'+str(p['source'])+'.npz').exists():
        raise ValueError('use only at a realized configuration')
    boxes=[dict(ids=I.tolist(),tangent_step=d[:33].tolist(),score_guess=raw[1])for I,d,raw in zip(p['I'],p['d'],p['info'])]
    Path('runs/'+tag+'_dual.json').write_text(json.dumps(dict(label=str(p['ref']),records=boxes))+'\n')

if __name__=='__main__':
    os.environ['WIDE_DISCRETE']='0'
    menu,root,mode=sys.argv[1:4]
    alias=root+'pack'
    if not Path('runs/'+alias+'_dual.json').exists():convert(menu,alias)
    for j in map(int,sys.argv[4:]):
        tag=root+str(j)
        if Path('runs/'+tag+'_wave.json').exists():continue
        try:test(alias,j,tag,mode)
        except (ArithmeticError,ValueError,AssertionError)as exc:print('invalid',tag,str(exc)[:64],flush=True)

