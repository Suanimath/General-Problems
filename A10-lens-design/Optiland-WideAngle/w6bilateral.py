"""Finite-band eikonal matrix, exact cross-color checks, no CPU arithmetic."""
import argparse,time
from pathlib import Path
from w6gpu import cp,FLAGS,lens,getstate,upload,save,pulse,ident,NV
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    mod=cp.RawModule(code='\n'.join(Path(k).read_text() for k in ('w6ray.cuh','w6bilateral.cuh')),options=FLAGS)
    src=[getstate(k) for k in a.source]
    if any(v['phys'][5]!=v['phys'][6] or v['phys'][21]!=0. for v in src):raise ValueError('E3/4')
    b=len(src)
    L=upload([x for s in src for x in lens(s)]).reshape(b,NV)
    y=cp.empty((b,4,9,12))
    z=cp.empty((b,4,8))
    mod.get_function('bilateral')((b,),(4,),(L,y,z))
    pulse(force=True)
    err=cp.max(cp.abs(z[:,:,:3]))
    if not (err<2.e-12).item():raise RuntimeError(('finite concomitant',err.item()))
    data=dict(params=vars(a),device=ident(),max_error=err.item(),official=False,
        units='mm, launch coordinates = normalized pupil and tangent / tan(30 deg), common entrance plane',
        orientation='d-ray left, variable ray right. Rows 1..8 then totals. Column 0 for totals = direct change in J.',
        names='FFcross Fnet Flocal Fopacity dd dnet dlocal dopacity DCcross Cnet Clocal Copacity',
        diagnostics='Ferror derror Cerror Fheight dheight Cheight left_height left_momentum',cases={})
    for i,k in enumerate(a.source):
        t=dict(glass=src[i].get('glass'),matrix=dict(zip(['00','01','10','11'],y[i].get().tolist())),check=z[i].get().tolist())
        data['cases'][k]=t
        print('bilinear',k,data['max_error'],t['matrix']['00'][-1],flush=True)
    data['wall']=time.monotonic()-start
    save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3','runs/w6margin2.best.json','s4ash'])
    p.add_argument('--out',required=True)
    main(p.parse_args())
