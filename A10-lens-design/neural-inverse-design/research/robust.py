from design import *
class Budget(Exception):
    pass

def robust(k,origin,weight=2e-6,cap=300):
    history=[]
    valid=0
    t=time.perf_counter()
    def obj(x):
        nonlocal valid
        if valid==120: raise Budget()
        a=chart(x,k,k,origin,.03)
        g=geometry(a)
        v=max(0,.02-1e-8-g['min_edge_mm'],abs(g['efl_mm']-efl)-.05,g['max_curvature']-.08)
        if v: j=100+v
        else:
            valid+=1
            s=score(a,ref,fold=True)
            j=s['loss']+weight*max(f['rms_um'] or 1e6 for f in s['fields'])**2
        history.append(dict(x=x.tolist(),j=j,violation=v))
        return j
    n=12-4*k
    try:
        res=minimize(obj,np.zeros(n),method='COBYQA',bounds=[(-10,10)]*n,
                     options=dict(maxfev=cap,initial_tr_radius=1.,final_tr_radius=.001))
        msg=res.message
    except Budget:
        msg='trace budget'
    winner=min((r for r in history if not r['violation']),key=lambda r:r['j'])
    a=chart(winner['x'],k,k,origin,.03)
    return a,dict(history=history,seconds=time.perf_counter()-t,message=msg,valid=valid)
