"""Independent Arb ray trace at the algebraic focal endpoint. No
d-line slope-jump formula is used by this second implementation."""
from d5_scalecheck import *
from d5_scale import use_with
import d5_cartesian as c
def ball(x):
    if not isinstance(x,Rat):return c.ar(x)
    a,b=c.ar(x.l),c.ar(x.r)
    return a.union(b)
def at(P,I):
    y,gap=isolate(P,I,raw=True)
    report=dict(geometry=dict(elements=[dict(refractive_indices_FdC=G[i])for i in I]))
    def system(key,u):return y[:4],y[4:],1
    z=use_with(c.trace,dict(physical=system,ar=ball,report=lambda key:report))
    score,df,_=z('reference',[])
    return score,df,ball(y[-1])+df,gap
def run(tag='d5_endpoint',src='d5_scalecheckB'):
    t=time.monotonic()
    v=json.loads(Path('runs/'+src+'.json').read_text())
    P,cat,index=materials(v['frame'])
    c.ctx.prec=176
    rows=[]
    for entry in v['results']:
        j=entry['id'];I=cat[j]
        assert np.array_equal(entry['index'],I)
        score,df,d,gap=at(P,I)
        assert gap==entry['gap'] and entry['decreasing']
        lo,hi=entry['ends'][0]['score']
        assert c.ar(lo)<score<c.ar(hi)
        result=dict(id=j,pair=pair(I),precise=str(score),score=c.encl(score),defocus=c.encl(df),
              sensor=c.encl(d),improves_display=bool(score<c.ar(F('.00430057285'))),
              misses_display=bool(score>c.ar(F('.00430057285'))))
        print(result,flush=True);rows.append(result)
    out=dict(src=src,signature=hashlib.sha256(Path('d5_cartesian.py').read_bytes()).hexdigest(),precision=c.ctx.prec,
       observations=9216,source_digest=hashlib.sha256(Path('runs/'+src+'.json').read_bytes()).hexdigest(),
       elapsed=time.monotonic()-t,results=rows)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

