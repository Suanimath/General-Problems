"""High-order checks after eliminating an unrestricted common sensor.
The two colour components, both pupil coordinates and the three field
centroids all contribute to one and the same focus projection.
"""
import r3_oct_alts as optics
import r3_focusshift as shift
from r3_oct_alts import *
from r3_glass import load
from types import FunctionType


def bind(fn,**items):
    return FunctionType(fn.__code__,dict(fn.__globals__,**items),fn.__name__,fn.__defaults__)


def free_source(k):
    src,lab=bind(shift.source,source8=optics.alt_source)(k)
    for key,repl in [
        ('J nom(0.),den(0.);','J nom(0.),den(0.),total(0.);'),
        ('J a=v.u-cu,b=v.v-cv;','J a=v.u-cu,b=v.v-cv;total=total+I(nodes[3*p+2])*(x*x+y*y);'),
        ('J score=(J(0.)-nom)/den;','J score=(I(2500.)/I(9.))*(total-nom*nom/den);'),
        ('put(den.span());','')]:
        assert src.count(key)==1
        src=src.replace(key,repl)
    return src,lab


compiler=lru_cache(None)(bind(optics.compile_alt.__wrapped__,alt_source=free_source))
physical=bind(optics.model,compile_alt=compiler)


def run(label='r3free2',origin='r3oct4t',degree='2',scale='1',*ids):
    cat=catalog()
    t=time.monotonic();k=int(degree)
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK)
    if 0<soft<64*2**20:resource.setrlimit(resource.RLIMIT_STACK,(min(hard if hard>0 else 1<<30,64*2**20),hard))
    for i in (list(map(int,ids))or [474506,473365,481331,482465]):
        f=Path('runs/'+label+'_'+str(i)+'.json')
        if f.exists():
            p=read(f)
            assert p['id']==i and p['origin']==origin and p['degree']==k and p['scale']==scale
            assert p['source']==sha256(free_source(k)[0].encode()).hexdigest()
            assert p['pair']==cat[i].tolist() and p['analysis']==lower_model(p)
            print(label,i,'reuse');continue
        p=physical(origin,cat[i],k,scale)
        p.update(unrestricted_focus=True,id=i)
        q=lower_model(p);p['analysis']=q
        ref=load('r3focus')[1]
        if np.array_equal(ref,cat[i]):assert abs(q['center']-report('r3focus')['score'])<1.e-8
        print(label,i,'centre',q['center'],'lower',q['lower'],'remainder',q['higher'],'elapsed',time.monotonic()-t)
        f.write_text(json.dumps(p,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

