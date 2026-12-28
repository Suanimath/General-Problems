"""Continue to a spherical-stop design with additional engineering reserves.

τ controls absorption-only irradiance. c controls a minimum transmitted
cosine at the high-field meridional rim. d is the angular distortion budget.
All optical values are inside the same published competition limits.
"""
from x4safe import *

def fit(src,dst,safety='100',cosine='.20',floor='.64',E='23.54',F='3.81',dist='.0199'):
    assert dst.startswith('x4')
    safety,cosine,floor,E,F,dist=map(float,(safety,cosine,floor,E,F,dist))
    if not (23.52<E<24.48 and 3.8<F<4.2 and 0<dist<.02 and safety>=1.):raise ValueError('spec')
    z,I=load(src);cfg=json.load(open('models/'+src+'.json'))
    y=np.r_[z,cfg['efl'],cfg['fno']]
    tick=time.monotonic();start=y.copy();trace=[]
    for t in (.08,.25,.55,1.):
        factor=1.+t*(safety-1.)
        cmin=np.sqrt(.09**2+t*(cosine**2-.09**2))
        task,_=setup13(src,cmin,floor,factor)
        task.dlimit=.019998+t*(dist-.019998)
        y[33:]=(1.-t)*start[33:]+t*np.array([E,F])
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(task,y,4,5,24,0,True,lm=4.e-6,marker=trace)
        print('raise',src,dst,factor,cmin,trace[-1]['accepted'],trace[-1]['raw'],trace[-1]['slack'],flush=True)
    for n,m,count,gridtype in [(5,6,32,0),(6,7,27,256),(8,9,18,256)]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(task,y,n,m,count,gridtype,True,lm=1.e-6,marker=trace)
    r,g,_=state(task,y,n,m,256)
    ct=proof(task,y)
    d=mtf(optical(y[:33],I,13,E,F),256)
    info=dict(src=src,elapsed=time.monotonic()-tick,trace=trace,estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),
       mtf=d,slack=float(min(g.v)),safety=safety,cosines=ct,required_cosine=cosine,exposure=floor,distortion=dist,E=E,F=F)
    save(dst,y[:33],I,13,E,F,predicted=val(r),gap=.0003*safety,margin=info['slack'])
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(info,indent=1)+'\n')
    print('margin',dst,info['estimate'],info['T_min'],min(ct),min(g.v),round(info['elapsed'],2),flush=True)
if __name__=='__main__':fit(*sys.argv[1:])

