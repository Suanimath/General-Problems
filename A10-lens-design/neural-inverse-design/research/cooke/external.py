"""C08 independent Optiland catalog evaluation. Run with the separate Optiland environment."""
from importlib.metadata import version
from time import perf_counter
import warnings
import numpy as np
import optiland.backend as be
import optiland.samples as samples
from optiland.samples import objectives
from common import BASE,read,save,Guard
from collections import Counter
FOLDER=BASE/'data/C08'
D=(5,7,9,11,13,15,17,19)
FIELDS=(.35,.7,1.)
def grids():
    def prod(nr,na,mirror=False):
        s,w=np.polynomial.legendre.leggauss(nr)
        angles=np.pi*(np.arange(na)+.5)/na
        base=np.array([(r*np.sin(a),r*np.cos(a),v/na) for r,v in zip(np.sqrt(.5+.5*s),.5*w) for a in angles])
        if mirror:return np.vstack([base,base*[-1,1,1]])*[1,1,.5]
        return base
    res={'ref':prod(64,64,True),'mid':prod(32,32,True)}
    for d in D:
        f=read(BASE/'data/C06/uniform.json') if d==5 else read(BASE/f'data/C07/cert/d{d:02}.json')['certificate']
        rule=np.array(f['xyw'])
        n=(d+1)//2
        nr=int(np.ceil(np.sqrt(len(rule))))
        na=len(rule)//nr
        res[f'c{d}']=rule
        res[f'p{d}']=prod(n,n)
        res[f'b{d}']=prod(nr,na)
    return res

def stats(x,y,i,w,ref=False):
    n=len(w)
    valid=np.isfinite(x)&np.isfinite(y)&np.isfinite(i)&(i>0)
    out=dict(n=n,invalid=int(n-valid.sum()),rms=None)
    if not valid.all():return out
    xmean=w@x if ref else 0.
    ymean=w@y
    R=np.sqrt(w@((x-xmean)**2+(y-ymean)**2))
    out['rms']=R
    if ref:
        m=n//2
        out['mirror']=float(max(max(abs(x[:m]+x[m:])),max(abs(y[:m]-y[m:])))/max(R,1.e-30))
    return out

def case(cls,grids):
    optic=cls()
    field_max=float(optic.fields.max_field)
    rows=[]
    if field_max<=0:return dict(issue='no off-axis field',rows=rows)
    wave=optic.wavelengths.primary_wavelength.value
    x,y,_=np.vstack(list(grids.values())).T
    # Single vector batch for each field. No optical updates between rules.
    for h in FIELDS:
        r=optic.trace_generic(Hx=np.zeros_like(x),Hy=np.full_like(x,h),Px=x.copy(),Py=y.copy(),wavelength=wave)
        X,Y,I=[np.asarray(a).ravel() for a in (r.x,r.y,r.i)]
        assert len(X)==len(x) and len(I)==len(x)
        start=0;results={}
        for k,a in grids.items():
            sl=slice(start,start+len(a));start+=len(a)
            results[k]=stats(X[sl],Y[sl],I[sl],a[:,2],k in ('ref','mid'))
        R=results['ref']['rms'];M=results['mid']['rms']
        reason='ok'
        if R is None or M is None:reason='invalid dense rays'
        elif R<=1.e-9:reason='near zero reference'
        elif max(results['ref']['mirror'],results['mid']['mirror'])>1.e-6:reason='asymmetric'
        elif abs(M/R-1)>1.e-5:reason='unstable reference'
        rows.append(dict(h=h,reason=reason,results=results))
    return dict(field_max=field_max,wave=wave,rows=rows)
def analyze(data):
    rows=[r for d in data for r in d['rows']]
    cases=[dict(**r,name=d['name']) for d in data for r in d['rows'] if r['reason']=='ok']
    summary=dict(n_lenses=len(data),lenses_accepted=len(set(c['name'] for c in cases)),n_rows=len(rows),
        valid=len(cases),reasons=Counter(r['reason'] for r in rows),
        skipped_lenses={d['name']:d['issue'] for d in data if 'issue' in d},table={},
        total_s=sum(v['seconds'] for v in data))
    if not cases:return summary
    for d in D:
        for method in 'cpb':
            k=method+str(d)
            errors=[]
            for c in cases:
                v=c['results'][k]
                if v['rms'] is not None:errors.append(abs(v['rms']/c['results']['ref']['rms']-1))
            e=np.array(errors)
            summary['table'][k]=dict(n=cases[0]['results'][k]['n'],fail=len(cases)-len(e),
                           median=np.median(e) if len(e) else None,p90=np.quantile(e,.9) if len(e) else None,
                           within=int((e<=1.e-3).sum()),max=e.max() if len(e) else None)
    for method in 'cpb':
        costs=[]
        for c in cases:
            z=[c['results'][method+str(d)] for d in D]
            hit=[y['n'] for y in z if y['rms'] is not None and abs(y['rms']/c['results']['ref']['rms']-1)<=1.e-3]
            costs.append(min(hit) if hit else None)
        v=[z for z in costs if z is not None]
        summary[method]=dict(known_after_scoring=True,first_hit=costs,failed=len(cases)-len(v),
                            median=np.median(v) if v else None,mean=np.mean(v) if v else None)
    return summary

def main():
    assert be.get_backend()=='numpy' and version('optiland')=='0.7.1'
    be.set_trace_threads(1)
    guard=Guard(FOLDER)
    allnames=list(dict.fromkeys([*samples.__all__,'WideAngle100FOV','ProjectionLens120FOV','ProjectionLens160FOV','WideAngle170FOV']))
    grid=grids()
    rows=[]
    for i,name in enumerate(allnames):
        path=FOLDER/f'{name}.json'
        if not path.exists():
            t=perf_counter()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('once')
                try:
                    cls=getattr(samples,name) if hasattr(samples,name) else getattr(objectives,name)
                    rec=case(cls,grid)
                except Exception as exc:
                    # Keep only classification, never store machine-specific filesystem paths.
                    rec=dict(issue=type(exc).__name__,rows=[])
                    print(name,'exception',str(exc)[:120],flush=True)
            save(path,dict(name=name,**rec,seconds=perf_counter()-t,
                            warnings=Counter(v.category.__name__ for v in w)))
        d=read(path)
        rows.append(d)
        print(name,d.get('issue',''),[r['reason'] for r in d['rows']],flush=True)
        guard.tick(i+1,len(allnames))
    summary=analyze(rows)
    save(FOLDER/'summary.json',dict(**guard.metadata,**summary,backend=be.get_backend(),optiland=version('optiland')))
    print({k:summary[k] for k in ('n_lenses','valid','reasons','skipped_lenses','total_s')})
if __name__=='__main__':main()
