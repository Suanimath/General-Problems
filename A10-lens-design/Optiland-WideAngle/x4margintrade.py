"""Split the axial and lateral safety budgets of the cemented objective."""
from x4focal import *

def trade(src,dst,radial='70',axial='180',dist='.0184',cap='.95',floor='.65'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.json').exists()
    r,h,d,c,f=map(float,(radial,axial,dist,cap,floor))
    assert 50<=r<=220 and 130<=h<=240 and 0<d<.02 and 0<c<=.9965
    job,x=chart(src,f,[True]*8)
    job.split_cap=True
    y=merge(np.r_[load(src)[0],x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    job.gap=.0003*r;job.blank_buffer=(1+.00001*r,.00012*r)
    job.margin=.00006*h
    job.cap_limit=c;job.dlimit=d
    job.starts=(23.58,24.42,3.82,4.18)
    tick=time.monotonic();trace=[]
    for n,m,count in [(6,7,33),(8,10,24)]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,count,256,True,lm=9.e-7,marker=trace,limit=.32)
        print(dst,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],job.physical_coordinates(y)[33:35],flush=True)
    a,g,_=state(job,y,n,m,256)
    z=job.physical_coordinates(y)
    a2,g2,_=SharedRows.evaluate(job,z,n,m)
    assert abs(val(a)-val(a2))<1.e-13 and min(g2.v)>-1.e-7 and min(g.v)>-1.e-7
    v=mtf(joint(z,job.I),256)
    info=dict(source=src,estimate=v['score'][0],T_min=float(np.min(v['absorption_only_transmission'])),nominal_bounds=job.starts,
         slack=float(min(g.v)),radial=r,axial=h,air_target_mm=job.gap,axial_margin_mm=job.margin,exposure=f,
         distortion=d,cap_limit=c,E=z[33],F=z[34],solver=trace,elapsed=time.monotonic()-tick,mtf=v)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(info,indent=1)+'\n')
    save(dst,z[:33],job.I,13,*z[33:35],joint=True,contact_after_element=3,predicted=val(a),gap=job.gap,axial_margin_mm=job.margin,
         nominal_bounds=job.starts,margin=info['slack'],cap_limit=c,dlimit=d)
    print('reserve',dst,info['estimate'],info['T_min'],job.gap,job.margin,flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:trade(*s.split(','))

