"""Resolve radial, azimuth and reoptimization errors on identical saved states. GPU only."""
from pathlib import Path
import time,argparse
import r6lag as L
from o6host import cp,pulse,ident
from r6gpu_search import read,upload,empty,down,kernel,launch,budget,Batch
from r6radau import FLAGS

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    rmod=cp.RawModule(code=Path('r6radau.cu').read_text(),options=FLAGS)
    mod=cp.RawModule(code='#define R6_METER 1\n'+'\n'.join(Path(f).read_text() for f in ('r6gpu_rays.cu','r6gpu_opt.cu')),options=FLAGS)
    doc=dict(params=vars(a),device=ident(),official=False,grid=[],
             stats='traced max_abs_err rms_err bias underprices eligible_underprices best_frozen_discrepancy',
             frozen_fields='score min_slack error_to_16x64 intensity_x intensity_y by_field_color_sums_in_score_units',
             outer_rings='Gauss rings outside-in or Radau interior inside-out, followed by the full rim contribution')
    rows=[]
    for src in a.source:
        v=read(src)
        if v['source']!='models/f4n5.report.json':raise ValueError('anchor')
        rows.extend(v[a.stage]['states'])
    z=upload(rows);n=len(z)
    items=[(16,64,192,0),(3,6,16,0),(3,64,192,0),(16,6,192,0),
           (4,5,14,1),(5,4,14,1),(4,6,10,1),(5,5,9,1),(6,12,32,0),(7,14,48,0)]
    def argmin(v):
        return int(cp.argmin(v).item())
    for i,(nr,na,rim,kind) in enumerate(items):
        b=Batch(mod,5,len(z),(nr,na,rim),1.e3,3.e-6)
        if kind:launch(rmod,'rings6',b.N,(nr,na,rim,b.p))
        m=empty(4);bad=cp.zeros(1,cp.int32)
        kernel(rmod,'rule6',1,(b.p,b.N,2*nr if kind else 2*nr-1,2*min(na,rim)-1,m,bad),threads=1)
        if bad.item():raise ValueError(('moment',down(m)))
        vals=[];chan=[];coats=[];contacts=[]
        for j in range(0,n,8):
            W,A,_,score=b.evaluate(z[j:j+8])
            size=len(score)
            energy=cp.square(W.reshape(size,5,3,b.N,2))/625.
            chan.append(energy.sum(axis=3))
            vals.append(score)
            contacts.append(A[:,:,0])
            # Angular x/y, both signs by symmetry. Add rim to the corresponding endpoint ring.
            ring=energy.sum(axis=(1,2,4))
            coats.append(cp.concatenate([ring[:,1:1+na*nr].reshape(size,nr,na).sum(axis=2),ring[:,1+na*nr:].sum(axis=1,keepdims=True)],axis=1))
            pulse()
        values=cp.concatenate(vals);profile=cp.concatenate(chan)
        radial=cp.concatenate(coats);contact=cp.concatenate(contacts)
        y=values[:,1]/625.
        feasible=(values[:,3]==0.)&(values[:,2]>=-1.e-7)
        if i==0:
            ref=y.copy();valid=values[:,3]==0.;refprofile=profile.copy()
            anchor=argmin(cp.where(feasible,y,1.e70))
            doc.update(reference_row=anchor,reference_score=down(y[anchor:anchor+1]))
        if i==1:
            chosen=argmin(cp.where(feasible,y,1.e70))
            doc['coarse_winner']=chosen
            doc['grid'][0]['coarse_selected']={k:v[chosen] for k,v in cached.items()}
        valid2=valid & (values[:,3]==0.)
        if not cp.any(valid2).item():raise ValueError('empty grid')
        err=y-ref
        err_ok=err[valid2]
        better=y<a.target
        ix=argmin(cp.where(feasible,y,1.e70))
        stats=cp.stack([valid2.sum(),cp.max(cp.abs(err_ok)),cp.sqrt(cp.mean(err_ok**2)),cp.mean(err_ok),
                        cp.sum(valid2 & better),cp.sum(valid2 & feasible & better),err[ix]])
        frame=dict(grid=(nr,na,rim,kind),rays_per_field_color=b.N,moments=down(m),stats=down(stats),best_row=ix)
        data=dict(score=down(y),slack=down(values[:,2]),error=down(err),
                  xy=down(profile.sum(axis=(1,2))),field=down(profile.sum(axis=(2,3))),
                  field_color=down(profile.sum(axis=3)),distribution=down(radial),
                  worst_constraint=down(cp.argmin(contact,axis=1)))
        frame['best']={k:v[ix] for k,v in data.items()}
        if not i:cached=data
        else:frame['coarse_selected']={k:v[chosen] for k,v in data.items()}
        if i==1:
            frame['coarse_deficit_by_field_color']=down((refprofile[chosen]-profile[chosen]).sum(axis=2))
        doc['grid'].append(frame)
        print('grid',frame['grid'],frame['stats'],'best',ix,frame['best']['score'],'frozen',frame.get('coarse_selected',{}).get('score'),flush=True)
        pulse()
    doc.update(trace_budget=budget(mod),wall_seconds=time.monotonic()-t)
    L.save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['runs/r6pair01.json'])
    p.add_argument('--out',required=True)
    p.add_argument('--stage',default='coarse')
    p.add_argument('--target',type=float,default=.00004236011072940581)
    main(p.parse_args())

