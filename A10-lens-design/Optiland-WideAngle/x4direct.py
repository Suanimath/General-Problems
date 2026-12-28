"""Test the full projected step before trying a long spectral continuation.
Only proposals from x4sparse.py and x4adjoin.py store the correct chart.
A trial that never reaches its exact real materials is not saved as a lens.
"""
from x4couple import *
from x4sparse import design_point

def direct(data,row,tag,floor,niter=10):
    src=str(data['ref'])
    I=data['I'][row];y=data['base']+data['d'][row]
    assert I[2]==grey and sum(I==grey)==1
    y[35:]=coords[I].ravel()
    if 'axis'in data and str(data['axis'])in ('focal','corner'):
        cfg=json.load(open('models/'+src+'.json'))
        a,b,c,d=(23.54,24.46,3.81,4.19) if cfg['gap']>.003 else (23.52001,24.47999,3.800002,4.199998)
        y[33]=np.clip(y[33]+y[31],a,b)
        y[34]=np.clip(y[34]+.02*y[21],c,d)
    job,_=design_point(src,I=I,fix=[True]*8)
    if 'axis'in data and str(data['axis'])=='corner':
        from x4corner import SharedRows
        job.__class__=SharedRows;job.split_cap=True
    job.extras=tuple(sorted(set(np.arange(.5,30.01,.5))-set(job.fields)))
    job.floor=floor
    z=merge(geometry(job,merge(y)))
    job.zero=np.argmax(abs(z[:16]))
    t0=time.monotonic();history=[]
    r,g,_=state(job,z,4,5)
    score0,slack0=val(r),float(g.v.min())
    if score0>.18 or slack0<-.50:raise ValueError((score0,slack0))
    with contextlib.redirect_stdout(io.StringIO()):
        z=merge(solve(job,z,4,5,niter,0,True,lm=8.e-6,marker=history,limit=.35))
    r,g,_=state(job,z,4,5)
    score,slack=val(r),float(g.v.min())
    rec=dict(src=src,row=row,score0=score0,slack0=slack0,score=score,slack=slack,trace=history)
    if score<.0038 and slack>-.00025:
        d=mtf(joint(z,I),128)
        rec.update(estimate=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])))
        save(tag,z[:33],I,13,*z[33:35],joint=True,contact_after_element=3,predicted=score,gap=job.gap,margin=slack,
             cap_limit=job.cap_limit,dlimit=job.dlimit)
    rec['seconds']=time.monotonic()-t0
    print(tag,round(score0,6),round(slack0,6),rec.get('estimate'),rec.get('T_min'),round(score,8),round(slack,8),round(rec['seconds'],2),flush=True)
    Path('runs/'+tag+'_direct.json').write_text(json.dumps(rec,indent=1)+'\n')

def batch(menu,prefix,rows='all',floor='.644',niter='10'):
    assert prefix.startswith('x4')
    data=np.load('models/'+menu+'.npz')
    todo=range(len(data['I'])) if rows=='all'else map(int,rows.split('+'))
    for row in todo:
        tag=prefix+str(row)
        if Path('runs/'+tag+'_direct.json').exists():continue
        try:direct(data,row,tag,float(floor),int(niter))
        except (ArithmeticError,AssertionError,ValueError)as e:
            print('skip',tag,str(e)[:105],flush=True)

if __name__=='__main__':
    for a in sys.argv[1:]:batch(*a.split(','))

