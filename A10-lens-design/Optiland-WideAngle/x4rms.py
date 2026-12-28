"""Independent quadrature convergence and full-pupil checks before official grading."""
from optical import *
from x4faceaudit import inspect
def quality(key,rings=(16,32,64)):
    s,j,R=get(key)
    tables=[];record={}
    for nr in rings:
        u,w=np.polynomial.legendre.leggauss(nr)
        az=np.arange(4*nr)*(np.pi/(2*nr))
        P=np.column_stack((np.outer(np.sqrt((1.+u)/2.),np.sin(az)).ravel(),np.outer(np.sqrt((1.+u)/2.),np.cos(az)).ravel()))
        weight=np.repeat(w,4*nr)/(2.*4*nr*3)
        values=[]
        for f in [0.,10.,20.,30.]:
            rays=np.array([beam(s,j,R,f,i,P)for i in range(3)])
            point=rays[:,:,:2]
            ctr=(point*weight[None,:,None]).sum(axis=(0,1))
            values.append(float(np.sqrt((((point-ctr)**2).sum(axis=2)*weight).sum())))
        tables.append(values)
    a=np.array(tables);change=abs(np.diff(a,axis=0))/a[1:]
    d=mtf((s,j,R),256)
    rec=dict(baseline=key,rings=rings,rms_mm=tables,relative_changes=change.tolist(),
         predicted=d['score'][0],T_min=float(np.min(d['absorption_only_transmission'])),peak_relative=float(change.max()))
    print(key,round(d['score'][0],10),round(rec['T_min'],5),np.round(a[:,-1]*1000.,6),np.round(change[:,-1],8),flush=True)
    target=Path('runs/'+key+'_rms_grid.json')
    if key.startswith(('x4','s4'))and not target.exists():target.write_text(json.dumps(rec,indent=1)+'\n')
    return rec
if __name__=='__main__':
    for k in sys.argv[1:]:
        try:quality(k)
        except (ValueError,FileNotFoundError,ArithmeticError)as e:print('failed',k,str(e)[:72],flush=True)

