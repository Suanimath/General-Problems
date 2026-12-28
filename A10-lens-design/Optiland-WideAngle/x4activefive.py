"""Run five-catalogue ranking about a physically realized active chart.

Keep three glasses fixed while predicting all remaining actual choices.
The stored 59-vector contains actual indices, without a convex-hull fit.
Profiles use the same shared-sphere and EFL Jacobians as the relaxed fits.
"""
from x4five import *

def anchor(src,key,order='52618',floor='.60',width='109',style='tight'):
    assert key.startswith('x4') and not Path('models/'+key+'.npz').exists()
    assert len(order)==len(set(order))==5 and '3'not in order and '5'in order
    tag=key+'Point';path=Path('models/'+tag+'.npz')
    assert not path.exists()
    job,x=chart(src,float(floor))
    job.lock[:]=[str(i+1)not in order for i in range(8)]
    job.split_cap=True
    y=merge(np.r_[load(src)[0],x[33:35]])
    r,g,_=state(job,x,6,7,256);a,b,_=state(job,y,6,7,256)
    assert abs(val(r)-val(a))<1.e-10 and np.max(abs(g.v-b.v))<1.e-8
    assert min(g.v)>-1.e-6
    assert np.array_equal(x[35:].reshape(8,3),coords[job.I])
    assert job.I[2]==grey and job.I[4]==names.index('SCHOTT:SF66')
    q=dict(source=src,actual=True,score_model=val(r),cap=job.cap_limit,floor=job.floor,
           fixed=[int(v+1)for v in np.flatnonzero(job.lock)],minimum=float(min(g.v)))
    np.savez(path,ref=src,I=job.I,lock=job.lock,x=x,slot=13)
    Path('runs/'+tag+'_relax.json').write_text(json.dumps(q,indent=1)+'\n')
    prepare(tag,key,order,floor,width,style)
    menu=json.load(open('runs/'+key+'_five.json'))['candidates']
    table=menu[order.index('5')]
    print('ranks',src,key,[(name,table.index(name)if name in table else None)
          for name in ('SCHOTT:SF66','SCHOTT:N-SF66','SCHOTT:P-SF67','SUMITA:K-PSFn1','SUMITA:K-PSFn2')],flush=True)

def direct(src,key):
    assert key.startswith('x4') and not Path('models/'+key+'.npz').exists()
    job,x=chart(src,.60)
    assert names[job.I[4]]=='SCHOTT:SF66'
    options=['SCHOTT:N-SF66','SCHOTT:P-SF67','SUMITA:K-PSFn1','SUMITA:K-PSFn2','SCHOTT:P-SF68']
    V=job.I[None,:].repeat(len(options),axis=0)
    V[:,4]=[names.index(v)for v in options]
    assert all(q in known and names[q]not in excluded for q in V[:,4])
    np.savez('models/'+key+'.npz',ref=src,slot=13,base=x,axis='corner',I=V)
    print(key,src,options,flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

