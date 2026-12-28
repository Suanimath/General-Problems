"""Verify index coverage, theory inputs and representative projections on CPU."""
from r2_materialbound import (sorted_glass,prelim,IREF,REF,bracket,Q,G,names,metric,grid)
from r2_boundder import refine
from pathlib import Path
import json,time,sys,hashlib
import numpy as np


def read(path):return json.loads(Path(path).read_text())


def check(tag,total=0,group_size=6):
    stats=read('runs/'+tag+'.json')
    assert stats['sha256']==hashlib.sha256(Path('models/'+tag+'.npz').read_bytes()).hexdigest()
    comp=stats['power_compensation']
    d=bracket(Q(stats['delta_mm']))
    labels,sep=sorted_glass()
    eligible,count=prelim(labels,d,comp)
    assert len(labels)==stats['unique_spectra'] and sep==stats['abbe_sep_lower']
    assert count==stats['stats']
    eligible=eligible[(eligible!=IREF).any(axis=1)]
    q=np.load('models/'+tag+'.npz')
    assert np.array_equal(eligible,q['i']) and q['valid'].all()
    scores=q['bounds']
    assert min(scores[:,0])==stats['geometric_lower']
    assert np.isfinite(scores).all() and np.all(scores[:,0]<=scores[:,1])
    initial=int((scores[:,0]<=REF['score']).sum())
    assert initial==stats['unresolved']
    if total:
        indices=[];projected=[]
        for j in range(total):
            with np.load('models/'+tag+'cert'+str(j)+'.npz')as cert:
                indices.append(cert['subset']);projected.append(cert['data'])
        idx=np.concatenate(indices);output=np.concatenate(projected)
        assert np.array_equal(idx,np.flatnonzero(scores[:,0]<.00455))
        assert np.isfinite(output).all() and np.all(output[:,1]<=output[:,2])
        assert np.all(output[:,0]<=output[:,2]) and np.all(output[:,1]<=scores[idx,1])
        scores[idx,0]=np.maximum(scores[idx,0],output[:,0])
        assert np.all(scores[idx,0]<=scores[idx,1])
        witnesses=[]
        p=np.r_[np.argsort(scores[idx,0])[:group_size],np.linspace(0,len(idx)-1,group_size,dtype=int)]
        for j in np.unique(p):
            k=idx[j]
            compcheck=refine(eligible[k],d,comp)
            lo,hi=compcheck['at_center']
            assert lo<=output[j,2] and hi>=output[j,1] and hi>=output[j,0]
            witnesses.append(dict(row=int(k),gpu=output[j].tolist(),cpu=compcheck))
    else:
        tight=read('runs/'+tag+'_tight.json')
        proofs=tight['mean_value_refinements']
        idx=np.array([r['row']for r in proofs],dtype=int)
        assert np.array_equal(idx,np.flatnonzero(scores[:,0]<=REF['score']))
        witnesses=[]
        for row in proofs:
            k=row['row'];i=eligible[k]
            assert names[i[0]]==row['first'] and names[i[1]]==row['second']
            assert np.array_equal(row['raw'],scores[k])
            p=refine(i,d,comp)
            assert p['certified']==row['certified']
            scores[k,0]=max(scores[k,0],p['certified'][0])
        assert np.min(scores[:,0])==tight['geometric_lower']
    worst=np.argsort(scores[:,0])
    out=dict(input=tag,power_compensation=comp,box_half_width_mm=stats['delta_mm'],
       smallest_abbe_separation_lower=sep,first_power_upper=count['power1_upper'],
       ordered_low_V_count=count['raw'],surviving_EFL=count['efl_pass'],surviving_FC=count['fc_pass'],
       candidates=len(eligible),raw_unresolved=initial,derivative_rows=len(idx),
       unresolved=int((scores[:,0]<=REF['score']).sum()),score_lower=float(np.min(scores[:,0])),
       lowest_bounds=[dict(first=names[eligible[k,0]],second=names[eligible[k,1]],lower=float(scores[k,0]))for k in worst[:10]],
       independent_control=witnesses)
    print('coverage',tag,len(eligible),'lower',out['score_lower'],'unresolved',out['unresolved'])
    Path('runs/'+tag+'_coverage.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':check(sys.argv[1],*map(int,sys.argv[2:]))
