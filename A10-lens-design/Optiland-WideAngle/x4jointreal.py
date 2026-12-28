"""Same-profile refinement for either small or enlarged hardware reserves."""
from x4sparse import *

def fit(src,dst,floor='.65',mode='standard'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.json').exists()
    cfg=json.load(open('models/'+src+'.json'))
    job,x=design_point(src,fix=[True]*8)
    assert cfg['joint']and (job.I==grey).sum()==1
    job.floor=float(floor)
    y=merge(np.r_[load(src)[0],x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    plan=dict(standard=[(5,6,20,0),(6,7,24,256),(8,10,22,256)],
         local=[(6,7,20,256),(8,10,21,256)],tight=[(8,10,18,256),(10,12,15,256)])
    trace=[];tick=time.monotonic()
    for n,m,cycles,disk in plan[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=merge(solve(job,y,n,m,cycles,disk,True,lm=9.e-7,marker=trace))
        print(src,dst,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],flush=True)
    r,g,M=state(job,y,n,m,disk)
    d=mtf(joint(y,job.I),256)
    result=dict(source=src,joint=True,estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),
        slack=float(min(g.v)),safety=job.gap/.0003,exposure=job.floor,elapsed=time.monotonic()-tick,
        solver=trace,cap_limit=job.cap_limit,distortion=job.dlimit,E=y[33],F=y[34],mtf=d)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(result,indent=1)+'\n')
    print('goal',dst,result['estimate'],result['T_min'],result['slack'],round(result['elapsed'],2),flush=True)
    assert result['slack']> -1.e-7
    save(dst,y[:33],job.I,13,*y[33:35],joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,
         margin=result['slack'],cap_limit=job.cap_limit,dlimit=job.dlimit)

if __name__=='__main__':
    for s in sys.argv[1:]:fit(*s.split(','))

