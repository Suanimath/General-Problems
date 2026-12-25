"""C03. Classify stationary candidates, then certify and compare with C02b."""
import numpy as np
from common import Guard,BASE,read,save
from model import Model
from intervals import newton,make_center,certify,ctx,A
from upstream import make,check
from geometry import original
from time import perf_counter
from collections import Counter

def polish(m,raw):
    x=np.array(raw)
    for _ in range(9):
        step,g,w=newton(m,x)
        if w.min()<=0 or np.max(abs(step))>.002: return None
        x-=step
        if max(abs(x))>=.1: return None
        if max(abs(step))<5.e-13:return x

def candidates():
    out=BASE/'data/C03'
    m=Model()
    sets=[]; omitted=Counter()
    for batch in sorted(out.glob('batch*.json')):
        for run in read(batch)['runs']:
            if run['merit'] is None or max(abs(np.array(run['x'])))>=.0999999:
                omitted['invalid_or_bound']+=1
                continue
            x=np.array(run['x'])
            r,J=m.evaluate(x,True)
            g=max(abs(J.T@r)/np.linalg.norm(J,axis=0))/np.linalg.norm(r)
            if g>=1e-3:
                omitted['gradient']+=1
                continue
            for s in sets:
                if max(abs(x-s['x']))<2.e-4:
                    s['members'].append(run['id'])
                    break
            else:
                try:
                    y=polish(m,x)
                except (ValueError,ArithmeticError,TypeError,np.linalg.LinAlgError):
                    y=None
                if y is None:
                    omitted['unpolished']+=1
                    continue
                for s in sets:
                    if max(abs(y-s['x']))<1.e-7:
                        s['members'].append(run['id'])
                        break
                else:
                    sets.append(dict(x=y,members=[run['id']],phi=m.phi(y)))
    return sorted(sets,key=lambda s:s['phi']),omitted

def audit_roots():
    check(); ctx.prec=224
    out=BASE/'data/C03'
    assert len(list(out.glob('batch*.json')))==128
    guard=Guard(out/'cert')
    opt=make()
    groups,omitted=candidates()
    print(len(groups),omitted,flush=True)
    save(out/'groups.json',dict(groups=groups,omitted=omitted))
    old=[read(BASE/f'data/C02b/cluster{i:02}.json')['certificate'] for i in range(10)]
    centers=np.array([c['center'] for c in old],dtype=float)
    items=[]
    for i,g in enumerate(groups):
        p=out/f'cert/min{i:02}.json'
        if not p.exists():
            t=perf_counter()
            d=np.max(abs(centers-g['x']),axis=1)
            match=int(np.argmin(d)) if min(d)<1e-7 else None
            rec=dict(i=i,matched=match,count=len(g['members']),distance_to_C02b=min(d),verified=False)
            try:
                center=old[match]['center'] if match is not None else make_center(g['x'])
                cert=certify(center,branch_check=True)
                rec.update(certificate=cert,verified=True)
            except (ValueError,ArithmeticError,ZeroDivisionError) as e:
                center=g['x']
                rec['issue']=str(e)
            rec.update(upstream=original(np.array(center,dtype=float),opt),seconds=perf_counter()-t)
            save(p,rec)
        z=read(p)
        v=z['upstream']
        print(i,round(v['merit'],4),z['count'],z['matched'],z['verified'],z.get('issue'),v.get('n_back'),v.get('min_gap'),flush=True)
        items.append(z)
        guard.tick(i+1,len(groups),True)
    # Boxes from the two studies with no matched ancestor are rigorously disjoint.
    allcert=old+[r['certificate'] for r in items if r['verified'] and r['matched'] is None]
    for i,c in enumerate(allcert):
        for d in allcert[:i]:
            assert any(abs(A(a)-A(b))>A(c['radius'])+A(d['radius']) for a,b in zip(c['center'],d['center']))
    save(out/'cert/summary.json',dict(n=len(items),verified=sum(r['verified'] for r in items),union=len(allcert),
        seconds=sum(r['seconds'] for r in items),new=[r['i'] for r in items if r['matched'] is None and r['verified']]))
if __name__=='__main__':audit_roots()
