"""Move the actual cemented prescription toward larger fabrication margins."""
from x4contact import *

def reserve(src,dst,safety='100',cap='.95',floor='.61',E='23.54',F='3.81',dist='.0199',edge='max'):
    assert dst.startswith(('x4','s4'))and not Path('models/'+dst+'.json').exists()
    s,c,f,E,F,d=map(float,(safety,cap,floor,E,F,dist))
    assert edge in ('max','split')
    assert 1<=s<=250 and .82<c<=.9965 and 0<f<.8
    assert 23.52<E<24.48 and 3.8<F<4.2 and 0<d<.02
    now=time.monotonic()
    cfg=json.load(open('models/'+src+'.json'));z,I=load(src)
    assert cfg['joint']and cfg['contact_after_element']==3
    y=np.r_[z,cfg['efl'],cfg['fno']]
    y0=merge(y)
    source=mtf(joint(y,I),128)
    f0=min(float(np.min(source['absorption_only_transmission']))-.003,f)
    trace=[]
    for t in (.07,.22,.50,.78,1.):
        factor=1.+t*(s-1.)
        job,_=setup13(src,.1,f0+t*(f-f0),factor,step=.125)
        job.__class__=Contact;job.cap_limit=.9965+t*(c-.9965)
        if edge=='split':
            from x4corner import SharedRows
            job.__class__=SharedRows;job.split_cap=True
        job.dlimit=.019998+t*(d-.019998)
        y[33:]=(1.-t)*y0[33:]+t*np.array([E,F])
        with contextlib.redirect_stdout(io.StringIO()):
            y=merge(solve(job,y,4,5,25,0,True,lm=5.e-6,marker=trace))
        print('raise',src,dst,t,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],flush=True)
        if trace[-1]['slack']<-.0001:raise ValueError('no usable local step')
    for n,m,count,disk in [(5,6,25,0),(6,7,25,256),(8,10,23,256)]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=merge(solve(job,y,n,m,count,disk,True,lm=1.e-6,marker=trace))
    r,g,M=state(job,y,n,m,disk)
    d0=mtf(joint(y,I),256)
    note=dict(key=src,safety=s,cap_limit=c,exposure=f,distortion=d,E=E,F=F,elapsed=time.monotonic()-now,
        estimate=d0['score'][0],T_min=float(np.min(d0['absorption_only_transmission'])),slack=min(g.v),solver=trace,mtf=d0)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(note,indent=1)+'\n')
    print('reserve',dst,note['estimate'],note['T_min'],note['slack'],round(note['elapsed'],2),flush=True)
    assert note['slack']>-.0000001
    save(dst,y[:33],I,13,E,F,joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,margin=note['slack'])

if __name__=='__main__':
    for row in sys.argv[1:]:reserve(*row.split(','))

