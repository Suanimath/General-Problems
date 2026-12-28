"""Keep the mandatory circular aperture while changing its support surface.

Use the exact sphere/stop intersection for ray aiming. A curved coated stop
on an existing face is not a translated planar stop. All curvature and
spacing constraints on adjacent elements stay in force.
"""
from x4mount import *
from precheck import precheck
from polish import run

def site(src,slot,dst,cycles=34):
    assert dst.startswith('x4')
    p=json.load(open('models/'+src+'.json'))
    z,I=load(src)
    job,_=bright(src,fix=[True]*8,gridstep=.5,floor=.001)
    job.slot=slot;job.zero=int(np.argmax(abs(z[:16])))
    y=np.r_[z,E0,F0]
    if slot>=8:y[31]=0.
    elif slot!=p['slot']:y[31]=5.
    groups=dict(reference=src,new_stop=slot)
    start=time.monotonic()
    nominal=optical(y[:33],I,job.slot,*y[33:35])
    try:
        sample=mtf(nominal,96);groups['initial']=sample['score'][0]
    except (ValueError,ArithmeticError):groups['initial']=None
    os.environ['WIDE_DISCRETE']='0'
    trace=[]
    for n,m,limit in [(4,5,cycles),(5,6,20)]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,limit,0,True,lm=1.e-6,marker=trace)
        if trace[-1]['raw']>.00495:break
    r,g,M=state(job,y,6,7,256)
    nominal=optical(y[:33],I,job.slot,*y[33:35])
    d=mtf(nominal,128)
    elapsed=time.monotonic()-start
    checks=precheck(nominal,angles=np.arange(61)*.5,nr=96,margin=.00001)
    groups.update(proxy=val(r),slack=min(g.v),score128=d['score'][0],T_min=np.min(d['absorption_only_transmission']),
                  mtf=d,seconds=elapsed,trace=trace,checks=checks)
    print(src,dst,slot,groups['initial'],val(r),groups['score128'],groups['T_min'],min(g.v),checks['max_d'],round(elapsed,2),flush=True)
    save(dst,y[:33],I,slot,*y[33:],predicted=val(r),gap=.0003,margin=min(g.v))
    Path('runs/'+dst+'_surface.json').write_text(json.dumps(groups,indent=1)+'\n')
if __name__=='__main__':
    for arg in sys.argv[1:]:
        src,label,sites=arg.split(':')
        for key in sites.split(','):
            tag=label+key
            if Path('runs/'+tag+'_surface.json').exists():continue
            try:site(src,int(key),tag)
            except (ValueError,ArithmeticError,AssertionError)as exc:print('error',tag,str(exc)[:75],flush=True)

