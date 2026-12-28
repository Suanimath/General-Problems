"""Inspect all sign boundaries in the single remaining material branch."""
from r3_resolve import *
from r3_response import signs,prescription
from r3_close import regular,stage,pupil


def finish():
    src=np.load('runs/r3projected_close.npz')
    pairs,limits=merge(src['pairs'],src['boxes'])
    _,_,A,F,f=target(Q(1))
    assert len(pairs)==1
    p=pairs[0]
    n,m=[list(map(Q,G[unique[j]]))for j in p]
    left,right=[Q(float(x))/(1-Q(float(x)))for x in limits[0]]
    poly,rec=signs(n,m,A,F,f)
    valid=[q for q in rec['segments']if q['reason']=='pass']
    local=[q for q in valid if q['range_U'][0]<float(right)+1.e-12 and
               (q['range_U'][1] is None or q['range_U'][1]>float(left)-1.e-12)]
    print('sign count',rec['counts'],'possible',local[:6])
    source=make(n,m,A,F)
    u=(left+right)/2
    assert prescription(poly,u)==evaluate(source,u/(1+u))
    rec.update(pair=[names[unique[j]]for j in p],bracket=[float(left),float(right)],
               overlaps=local)
    # Independent of root isolation, continue the interval calculation with
    # a new expansion at the remaining midpoint. No endpoint is removed.
    anchor=limits.mean(axis=1)
    coeff=np.array([[centre(q,Q(anchor[0]))for q in source]])
    tab=np.load('runs/r3_projected_inputs.npz')
    order=tab['ab']
    sign=2.*(order[pairs[:,0]]>order[pairs[:,1]])-1.
    rim=np.load('runs/r3_pupil.npz')['rim']
    _,rad,theta=pupil()
    x=limits.copy();log=[]
    for j in range(18):
        if not len(x):break
        if j:
            m=x.mean(axis=1)
            assert np.all(m>x[:,0]) and np.all(m<x[:,1])
            x=np.vstack((np.column_stack((x[:,0],m)),np.column_stack((m,x[:,1]))))
        ii=np.zeros(len(x),dtype=int)
        codes,loc,vals=regular(pairs,anchor,coeff,sign,bracket(f),ii,x)
        if len(loc):codes[loc]=stage(unique[pairs[ii[loc]]],vals,rad,theta,rim,.00430065)
        x=x[codes==0]
        h=np.bincount(codes,minlength=17).tolist()
        log.append(h);print('round',j,h)
        if len(x)>2400:break
    rec.update(rounds=log,unresolved=len(x))
    Path('runs/r3remaining.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':finish()
