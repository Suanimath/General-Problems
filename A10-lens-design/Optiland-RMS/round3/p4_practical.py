"""Feasible geometry continuation as edge/vertex clearance is increased."""
from p4_final import *

def prepare(src,dst,row='0',reserve='.001',gap='.02',rim='.001'):
    if 'ab' in src and src.startswith('p4n1'):
        a=np.load('models/'+src+'.npz')
        index=np.argsort(a['stages'][:,-1])[int(row)]
        b=np.load('models/'+str(a['source'])+'.npz')
        x=a['x'][index].copy();i=b['I'][a['jobs'][index,0]]
    else:x,i=data(src,int(row))
    assert max(abs(qc.inverse(x[25:].reshape(6,3))-G[i]).ravel())<1.e-10
    print('prescription',desc(i),flush=True)
    profile=[]
    for scale in ([.1,.33,.62,1.]if float(gap)>.001 else [1.]):
        cfg=kk.setup('f4c',scale*float(reserve),scale*float(gap),scale*float(rim))
        cfg.update(efl=49.5+float(reserve)*scale,ids=desc(i),z=qc.unpack_fixed(x,i).tolist())
        def supply(level):
            if level<15:return CPU(cfg,level)
            g=grid(16,64,True)
            return CPU(cfg,level,np.vstack((np.zeros((1,3)),g,[[0.,1.,0.],[0.,-1.,0.]])))
        route=[(7,12.,34),(13,150.,30),(14,600.,18)]
        if scale==1.:route+=[(16,4800.,12)]
        x,v,trace=refine(x,exact(i),route,reg=.0008,provider=supply)
        print('fit',scale,v,trace[-1][4:6],flush=True)
        profile.append([scale,trace])
    np.savez('models/'+dst+'.npz',x=x[None],I=i[None],config=tuple(map(float,[reserve,gap,rim])))
    save('runs/'+dst+'_practical.json',dict(source=src,trial=profile,glass=desc(i),reserve=reserve,gap=gap,rim=rim))
if __name__=='__main__':prepare(*sys.argv[1:])

