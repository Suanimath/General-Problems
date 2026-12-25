"""D01. Local chart of a fixed 12-surface prescription."""
from pupil import states,score,geometry,dense,here,check
import numpy as np
from scipy.optimize import minimize
import json,time
ref=np.array(states()[0]['lens'])
efl=geometry(ref)['efl_mm']

def chart(x,contact,power,origin=ref,gap=0.):
    a=origin.copy()
    free=[i for i in range(len(a)) if not (contact and i in (5,7,9) or power and i==11)]
    a[free,0]+=1e-4*np.asarray(x)
    if contact:
        for i in [4,6,8]:
            c,d,_,r=a[i]
            r=min(r,a[i+1,3])
            s=c*r*r/(1+np.sqrt(1-(c*r)**2))-d+gap
            if abs(s)>=r: raise ValueError('sag branch')
            a[i+1,0]=2*s/(s*s+r*r)
    if power:
        y,u,n0=1.,0.,1.
        for c,d,n,_ in a[:-1]:
            u-=c*(n-n0)*y
            y+=d*u/n
            n0=n
        a[-1,0]=(u+1/efl)/(y*(a[-1,2]-n0))
    return a

def solve(contact,power,origin=ref,gap=0.,minimum=0.):
    history=[]
    t=time.perf_counter()
    def obj(x):
        a=chart(x,contact,power,origin,gap)
        g=geometry(a)
        violation=max(0,minimum-1e-8-g['min_edge_mm'],abs(g['efl_mm']-efl)-.05,g['max_curvature']-.08)
        j=100+violation if violation else score(a,ref,fold=True)['loss']
        history.append(dict(x=x.tolist(),j=j,violation=violation))
        return j
    n=12-3*contact-power
    res=minimize(obj,np.zeros(n),method='COBYQA',bounds=[(-10,10)]*n,
                 options=dict(maxfev=120,initial_tr_radius=1.,final_tr_radius=.001))
    a=chart(res.x,contact,power,origin,gap)
    return a,dict(history=history,seconds=time.perf_counter()-t,message=res.message)

if __name__=='__main__':
    out=here/'results/D01'
    out.mkdir(exist_ok=True)
    start=time.perf_counter()
    rows=[]
    for i,k in enumerate(['start','00','10','01','11']):
        check(out,i,5,time.perf_counter()-start)
        a,info=(ref,{}) if i==0 else solve(*map(int,k))
        g=geometry(a)
        s=score(a,ref)
        j=s['loss']
        rows.append(dict(lens=a.tolist(),loss=j))
        d=dense(a,ref)
        print(k,j,g['efl_mm'],g['min_edge_mm'],d['200']['mean_um'],d['200']['mean_area'],d['200']['worst_um'],sum(z['violation']>0 for z in info.get('history',[])))
        (out/f'{k}.json').write_text(json.dumps(dict(a=a.tolist(),geometry=g,score=s,dense=d,**info),allow_nan=False))
    (out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
    check(out,5,5,time.perf_counter()-start)
