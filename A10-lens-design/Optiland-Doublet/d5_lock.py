"""Write new candidate in a separate file. Acceptance always uses the pinned CLI."""
from d4_native import *
from functools import lru_cache

def refine_one(x,i,s,eps=2.e-8):
    from finish import refine
    # Near the summit the one-sided distance to the focal limit is the
    # dominant margin. Do not enlarge the allowed EFL or shrink the EPD.
    history=[]
    x=x.copy()
    for grid,nit in [(3,42),(4,35),(5,16)]:
        y=refine(x,i,s,grid,eps,nit)
        keep=None
        for name,u in [('current',x),('trial',y)]:
            rms,v,state=measure(u,i,s,5,0.)
            try:r,g,b=trace(u,i,s,16,32,fixed=True)
            except ArithmeticError:continue
            cost=float(r@r)
            if abs(cost-(rms/20.)**2)>1.e-9:continue
            if (min(g)>=-2.e-12 and v<=2.e-12 and b[9]<=101. and b[9]>=99. and b[19]>=-1.e-13):
                if keep is None or cost<keep[0]:keep=(cost,u)
            history.append(dict(grid=grid,which=name,score=cost,slack=float(min(g)),violation=v))
        x=keep[1] if keep else y
    return x,history

def lock(src,dst,row='0',eps='0.00000002'):
    from d4_check import check,write_lens
    a=np.load('models/'+src+'.npz')
    j=int(row)
    x=a['z'][j].copy();i=a['I'][j];s=int(a['s'][j])
    assert dst.startswith('d5') and not any(Path('models').glob(dst+'.*'))
    z,h=refine_one(x,i,s,float(eps))
    r,g,info=trace(z,i,s,16,64,fixed=True,full=True)
    e,v,b=trace(z,i,s,32,128,fixed=True,full=True)
    assert min(g)>=-1.e-10 and info[19]>=-1.e-12 and info[18]>0. and abs(r@r-e@e)<1.e-8
    assert measure(z,i,s,5,0.)[1]<1.e-10 and min(v)>=-1.e-9
    print('lock',src,dst,j,r@r,e@e,'geometry',z,flush=True)
    Path('runs/'+dst+'_refine.json').write_text(json.dumps(dict(src=src,row=j,margin=float(eps),history=h),indent=1)+'\n')
    save(dst,z,i,s,5,0.)
    write_lens(dst,Path('models/'+dst+'.optiland.json'))
    check(dst)
if __name__=='__main__':lock(*sys.argv[1:])
