"""Profile design transfer on a held-out denser pupil, then evaluate both.

Nominal geometry, material indices, the outer-aperture margin and the
evaluation function stay identical. Only the optimization quadrature is
changed, never the evaluation used for the contest.
"""
from x4focal import *
from x4sparse import primal

def metrics(src,dst):
    assert dst.startswith('x4')
    p=json.load(open('models/'+src+'.json'))
    z,ids=load(src)
    assert p['joint']and p['contact_after_element']==3 and len(p.get('contacts',[3]))==1
    v=joint(np.r_[z,p['efl'],p['fno']],ids)
    out={}
    for n in [256,512]:
        mt=mtf(v,n)
        item=dict(score=mt['score'][0],Tmin=float(np.min(mt['absorption_only_transmission'])),
           T_colour=np.min(mt['absorption_only_transmission'],axis=0).tolist(),fields=mt['mtf'])
        out[str(n)]=item
        print('exact autocorrelation',src,n,item['score'],item['Tmin'],item['T_colour'],flush=True)
    doc=dict(source=src,glasses=[names[o]for o in ids],grid=out,both_under_00295=max(r['score']for r in out.values())<.00295)
    Path('runs/'+dst+'_twins.json').write_text(json.dumps(doc,indent=1)+'\n')
    return doc

def refine(src,dst,floor='.46',mode='std'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.json').exists()
    job,x=chart(src,float(floor),[True]*8)
    job.split_cap=True
    z,I=load(src);y=merge(np.r_[z,x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    plans=dict(std=[(6,7,22,512),(8,10,22,512)],precise=[(8,10,18,512),(10,12,18,512)],
        fast=[(6,7,22,512)],coarse=[(5,6,30,0),(6,7,24,512)])
    trace=[];t0=time.monotonic()
    for n,m,calls,disk in plans[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,calls,disk,True,lm=3.e-7,marker=trace,limit=.35)
        print('integrate',dst,n,m,disk,trace[-1]['slack'],trace[-1]['raw'],flush=True)
    r,g,_=state(job,y,n,m,disk)
    v=job.physical_coordinates(y)
    assert min(g.v)>-1.e-7
    assert 23.52<v[33]<24.48 and 3.8<v[34]<4.2
    assert v[5]==v[6] and v[21]==0. and v[31]==0.
    save(dst,v[:33],I,13,*v[33:35],joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,
       margin=float(min(g.v)),dlimit=job.dlimit,cap_limit=job.cap_limit)
    results=metrics(dst,dst)
    note=dict(source=src,dense_refine=True,solver=trace,floor=job.floor,slack=float(min(g.v)),E=v[33],F=v[34],
      estimate=results['grid']['256']['score'],T_min=results['grid']['256']['Tmin'],cap_limit=job.cap_limit,
      distortion=job.dlimit,elapsed=time.monotonic()-t0,grid=results['grid'])
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(note,indent=1)+'\n')
    print(dst,note['estimate'],results['grid']['512']['score'],note['T_min'],note['slack'],round(note['elapsed'],2),flush=True)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
