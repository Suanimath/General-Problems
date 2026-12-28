"""Directional shadow values on the feasible, nominal EFL+F fixed branch."""
from polish import prepare,loss,np,sys,os,json
from scipy.optimize import nnls
from pathlib import Path


def labels(task):
    a=[f"{key}_{t+1}" for key,m in [('center',8),('axial',7),('edge',8),('rim',7),('cap+',16),('cap-',16)] for t in range(m)]
    a.extend(['BFD','total'])
    angles=(*task.fields[1:],*task.extras)
    a.extend([f'd{sig}_{t:g}' for sig in ('+','-') for t in angles])
    if task.slot<8:
        a.extend(['stop_in','stop_out','frac_in','frac_out'])
        if task.stop_clearance:
            a.extend(['stop_axis_in','stop_axis_out','stop_pupil_in','stop_pupil_out'])
            if task.full_stop:a.extend(['stop_blank_in','stop_blank_out'])
    return a


def pressure(key,N=0):
    os.environ['WIDE_DISCRETE']=str(N)
    f,x=prepare(key,.05,.003)
    labels_0=labels(f)
    r,g,M=f.evaluate(x,8,10)
    assert len(labels_0)==len(g.v)
    free=np.delete(np.arange(33),np.argmax(abs(x[:16])))
    idx=np.flatnonzero(g.v<3e-7)
    A=g.j[idx];h=2*(r.v@r.j)/8
    mult,res=nnls(A[:,free].T,h[free])
    reduced=h-mult@A
    price=dict(zip([labels_0[i] for i in idx],mult.tolist()))
    # This prediction need not survive active-set changes.
    cap={'axial':.04,'rim':.04,'center':.0025,'edge':.0025,'BFD':.0025,
         'total':.005,'d-':.000059,'d+':.000059,'stop':.015}
    prop={k:v*cap.get(k.split('_')[0],0) for k,v in price.items()}
    projection=np.linalg.lstsq(A[:,free],-np.array([cap.get(labels_0[i].split('_')[0],0)for i in idx]),rcond=None)[0]
    gain=-h[free]@projection
    result=dict(key=key,sampling=N,estimated=loss(r),nnls_norm=float(res),
        gradient_norm=float(np.linalg.norm(h[free])),multiplier=price,extrapolation=prop,
        total_projection=float(gain),d_efl=float(reduced[33]),d_fnum=float(reduced[34]))
    print(key,N,'marginal reductions',[(k,round(1.e6*v,4)) for k,v in prop.items() if v>0.], 'total dx1e6',gain*1e6,'E/F',reduced[33:],flush=True)
    Path(f'runs/{key}_shadow_{N}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    for key in sys.argv[1:]:
        for n in (0,256):pressure(key,n)
