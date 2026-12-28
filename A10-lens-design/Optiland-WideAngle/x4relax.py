"""Continuous spectral diagnostic with a free focal interval and a split cap.

Only the index-triplet coordinates move on a convex hull. Attenuation is
held at the parent glass spectrum here. This is a guide to real proposals,
neither a physical design nor a lower bound on the physical problem.
"""
from x4focal import *

def fit(src,tag,lock='3',floor='.65',mode='fast',cap='same'):
    assert tag.startswith('x4')and not Path('models/'+tag+'.npz').exists()
    job,x=chart(src,floor)
    job.split_cap=True
    if cap!='same':job.cap_limit=float(cap)
    assert job.cap_limit<=.9997
    job.lock[:]=[str(i+1)in lock for i in range(8)]
    assert job.lock[2] and sum(job.I==grey)==1
    time0=time.monotonic()
    r,g,_=state(job,x,4,5,0)
    q,u,_=job.evaluate(np.r_[load(src)[0],x[33:35]],4,5)
    assert abs(val(r)-val(q))<1.e-9 and max(abs(g.v-u.v))<1.e-7
    n0=val(r)
    plan=dict(fast=[(4,5,54,0),(6,7,24,256)],quick=[(4,5,53,0)],wide=[(5,6,60,0),(6,7,48,256),(8,10,24,256)])
    path=[x];stages=[]
    for n,m,count,disk in plan[mode]:
        x=solve(job,x,n,m,count,disk,True,lm=3.e-6,marker=stages,limit=.45)
        path.append(x)
        print(tag,n,stages[-1]['raw'],stages[-1]['slack'],stages[-1]['accepted'],job.physical_coordinates(x)[33:35],flush=True)
    z=job.physical_coordinates(x)
    r,g,M=state(job,x,8,10,256)
    spectrum=z[35:59].reshape(8,3);ids=known[(alpha[known].max(1)<.022)&(known!=grey)]
    e,k=cKDTree(coords[ids]).query(spectrum)
    nearest=ids[k];nearest[job.lock]=job.I[job.lock];e[job.lock]=0.
    size=np.linalg.norm(spectrum-coords[job.I],axis=1)
    info=dict(source=src,actual=False,cap=job.cap_limit,floor=job.floor,plan=plan[mode],seconds=time.monotonic()-time0,
       lock=lock,initial_low_order=n0,stages=stages,score=val(r),slack=min(g.v),minimum_fixed_absorption=min(job.T.v),
       nearest=[names[i]for i in nearest],distance=e.tolist(),motion=size.tolist(),E=z[33],F=z[34],spectra=spectrum.tolist())
    Path('runs/'+tag+'_relax.json').write_text(json.dumps(info,indent=1)+'\n')
    np.savez('models/'+tag+'.npz',ref=src,I=job.I,lock=job.lock,nearest=nearest,slot=job.slot,x=z,X=np.stack(path))
    print(tag,val(r),min(g.v),info['minimum_fixed_absorption'],info['nearest'],np.round(e,4),np.round(size,4),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:fit(*s.split(','))

