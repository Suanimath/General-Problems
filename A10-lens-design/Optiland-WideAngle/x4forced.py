"""Prescribe high-extinction positions and minimize the compensated local Lagrangian.

The user designates one or more positions; the other positions explore all
catalogue spectra by coordinate descent on the shape-eliminated model.
A prior on the geometry change regularizes far moves. No locally fitted
quadratic is a performance certificate.
"""
from x4path import *
from itertools import product
from curvature import universe,features
SF=names.index('SCHOTT:SF6G05')
positions=np.column_stack([np.arange(24).reshape(8,3),np.arange(24,48).reshape(8,3)])
def constraints(code):
    return {int(code[k])-1:{'g':grey,'s':SF}[code[k+1]]for k in range(0,len(code),2)}
def model(src):
    d=dict(np.load('models/'+src+'_curvature.npz'))
    return d
def nominate(src,code,cycles=5):
    data=model(src)
    I=data['I'];base=features[I];fixed=constraints(code)
    if grey in I:
        for i in np.flatnonzero(I==grey):fixed.setdefault(i,grey)
    rng=np.random.default_rng(911204)
    free=[i for i in range(8)if i not in fixed]
    good=universe[np.max(alpha[universe],1)<.026]
    seen=set()
    for kind,pen,reach in [(3,5.e-7,2.),(1,1.3e-6,1.),(0,1.5e-7,1.8),(2,4.e-7,1.4),(3,2.e-6,1.45)]:
        u,R,T=[data[k+str(kind)]for k in 'uRT']
        columns=data['cols'][:32]
        # At stationarity u = L_b. Check both forms using the fitted multipliers.
        total=data['grad']-data['lm']@data['jac']
        assert max(abs(u-total[32:]-T[columns].T@total[:32]))<1.e-10
        active=data['jac'][:,:32]@T[columns]+data['jac'][:,32:]
        assert abs(active).max()<1.e-7
        A=T/S[:,None]
        K=R+pen*(A.T@A+.34*np.eye(48))
        init=I.copy()
        for k,id in fixed.items():init[k]=id
        opts={}
        for i in free:
            p=positions[i];M=K[np.ix_(p,p)]
            menu=np.unique(np.r_[good,I[i]])
            delta=features[menu]-base[i]
            mask=np.linalg.norm(delta[:,:3],axis=1)<=reach
            dv=delta[mask]
            opts[i]=(p,menu[mask],dv,.5*np.sum((dv@M)*dv,axis=1)+dv@u[p])
        for c in range(cycles):
            idx=init.copy();delta=np.zeros(48)
            delta[positions]=(features[idx]-base)
            for j in range(9):
                start=idx.copy()
                for i in rng.permutation(free):
                    p,menu,dv,v=opts[i]
                    delta[p]=0.
                    val=v+dv@(K[p]@delta)
                    k=val.argmin()
                    idx[i]=menu[k];delta[p]=dv[k]
                if np.all(idx==start):break
            if tuple(idx)in seen:continue
            seen.add(tuple(idx))
            step=T@delta;gain=float(u@delta+.5*delta@R@delta)
            yield dict(source=src,intervention=code,index=idx.tolist(),ids=[names[a] for a in idx],
                estimated_delta=gain,regularized=float(u@delta+.5*delta@K@delta),movement=max(abs(step/S)),
                predicted_start=(data['x'][:33]+step).tolist(),blend=kind,trust=pen,reach=reach,
                active_displacement=float(np.max(abs(active@delta))),profile_slope=float(u@delta))

def generate(spec):
    src,codes,tag=spec.split(',')
    assert tag.startswith('x4')
    items=[]
    for code in codes.split('+'):
        rows=list(nominate(src,code))
        rows.sort(key=lambda d:d['regularized'])
        print(code,len(rows),'top',[(round(r['estimated_delta']*1.e6,1),round(r['regularized']*1.e6,1),round(r['movement'],2)) for r in rows[:3]],flush=True)
        items+=rows
    Path('runs/'+tag+'_menu.json').write_text(json.dumps(items,indent=1)+'\n')
if __name__=='__main__':
    for arg in sys.argv[1:]:generate(arg)
