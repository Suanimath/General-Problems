"""All-glass bound, final pass: a supporting hyperplane over centered rays."""
from r3_glass import *
from duty import pace


def bounds(pairs,factor,mod,rect=False):
    import cupy as cp
    tab=read('runs/r2_certexact.json')
    B=np.array(tab['frame'])
    radius,delta=Q(tab['radius'])*Q(factor),Q(tab['delta_efl_mm'])*Q(factor)
    if rect:
        width=[sum(abs(Q(a))*radius for a in row[:7])for row in B[:7]]+[delta]
        B=np.eye(8)
    else:width=[radius]*7+[delta]
    extent=np.array([float(iv.bracket(w).h) for w in width])
    fgap=101-exact(report('r2edge'))[-1]
    low=-extent
    extent[-1]=min(extent[-1],float(iv.bracket(fgap).h))
    delta=iv.Interval(low,extent)
    assert len(pairs)>0 and pairs.dtype==np.int32
    nodes,_,angles=pupil()
    z,x,b,gg,p,node,ang=map(cp.asarray,(inputs(0.),inputs(factor),B,G,pairs,nodes,angles))
    raw=[]
    func=mod.get_function('tangent')
    for a in range(0,len(p),384):
        pace(cp)
        sl=p[a:a+384]
        result=cp.empty((len(sl),8,3,4))
        func((len(sl)*24,),(128,),(z,x,b,gg,sl,np.int32(len(sl)),node,ang,result))
        raw.append(result.get())
    q=np.concatenate(raw)
    assert np.all(np.isfinite(q)) and np.all(q[:,:,:,0]<=q[:,:,:,1]) and np.all(q[:,:,:,2]<=q[:,:,:,3])
    assert np.all(q[:,:,:,1]<1.e9),'an enclosure failed'
    c,g=iv.box(0.),iv.box(0.)
    for f in range(3):
        c+=iv.Interval(q[:,:,f,0],q[:,:,f,1]);g+=iv.Interval(q[:,:,f,2],q[:,:,f,3])
    c=c*2500./9.;g=g*2500./9.
    e=iv.Interval(np.max(c.l,axis=1),np.min(c.h,axis=1))
    assert np.all(e.l<=e.h) and np.max(e.h-e.l)<1.e-7
    change=g*delta
    objective=e
    for j in range(8):objective=objective+change[:,j]
    return e,g,objective.l


def run(tag,rect=0,part=0,parts=1):
    import cupy as cp
    mod=cp.RawModule(code='\n'.join(Path(p).read_text()for p in ['r3_box.cu','r3_tangent.cu']),
                options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'],'compiling')
    mod.get_function('tangent')
    doc=read('runs/'+tag+'.json')
    with np.load('runs/'+tag+'.npz')as data:pairs=data['i']
    outtag=tag+('_physical'if rect else '_tilted')
    if part>=0:
        ix=np.arange(part,len(pairs),parts)
        print('incoming',len(ix))
        e,g,lo=bounds(pairs[ix],doc['factor'],mod,rect)
        if parts>1:
            print('part',part,'of',parts,'minimum',np.min(lo),'need',np.sum(lo<=doc['threshold']))
            np.savez_compressed('runs/'+outtag+'part'+str(part)+'.npz',ix=ix,lo=lo,
                               e=np.stack((e.l,e.h)),g=np.stack((g.l,g.h)))
            return
    else:
        lo=np.full(len(pairs),np.nan)
        E=np.full((2,len(pairs)),np.nan)
        G1=np.full((2,len(pairs),8),np.nan)
        for j in range(parts):
            with np.load('runs/'+outtag+'part'+str(j)+'.npz') as d:
                ix=d['ix']
                assert np.array_equal(ix,np.arange(j,len(pairs),parts))
                lo[ix]=d['lo'];E[:,ix]=d['e'];G1[:,ix]=d['g']
        assert np.all(np.isfinite(lo))
        e,g=iv.Interval(*E),iv.Interval(*G1)
    threshold=doc['threshold']
    ref=doc['reference_index']
    assert e.l[ref]<=report('r2edge')['score']<=e.h[ref]
    # A separately computed interval gradient at the anchor must overlap.
    d=np.array(read('runs/r2_certexact.json')['gradient_at_center'])
    if not rect:assert np.all((g.l[ref]<=d[:,1])&(g.h[ref]>=d[:,0]))
    keep=np.where(lo<=threshold)[0]
    print('retained',len(keep),'incoming',len(lo),'reference',ref)
    order=np.argsort(lo)
    rows=[]
    for k in order[:20]:
        row=dict(pair=[names[j]for j in pairs[k]],reference=(int(k)==ref),
                 center=e[k].pair(),lower=float(lo[k]),gradient=np.column_stack((g.l[k],g.h[k])).tolist())
        rows.append(row)
        if len(rows)<=4:print(row['pair'],row['center'],row['lower'])
    out=dict(threshold=threshold,physical_rect=bool(rect),factor=doc['factor'],
             inputs=len(pairs),retained=len(keep),others=int(len(keep)-(ref in keep)),
             rejected=int(len(lo)-len(keep)),evidence=rows)
    Path('runs/'+outtag+'.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed('runs/'+outtag+'.npz',i=pairs,low=lo,keep=keep,
                       center=np.stack((e.l,e.h)),gradient=np.stack((g.l,g.h)))


if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))

