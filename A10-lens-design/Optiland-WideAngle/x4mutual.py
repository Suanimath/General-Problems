"""Release the eighth absorption element while retaining exact real index."""
from x4contact import *
from x4couple import project,initialize
from optical import mtf

def replace(src,dst,which='8',kind='clear'):
    assert dst.startswith(('x4','s4')) and not Path('models/'+dst+'.json').exists()
    z,ids=load(src)
    assert ids[2]==grey
    cfg=json.load(open('models/'+src+'.json'))
    assert cfg['joint'] and cfg['slot']==13
    assert kind in ('clear','lowiron')
    clear=names.index('MISC:Rubin-'+kind)
    assert np.array_equal(G[clear],G[grey])
    old=ids.copy()
    for j in which:
        k=int(j)-1
        assert ids[k]in(grey,clear)
        ids[k]=clear if ids[k]==grey else grey
    args=np.r_[z,cfg['efl'],cfg['fno']]
    s0,j0,R0=joint(args,old);s1,j1,R1=joint(args,ids)
    assert np.array_equal(s0[:,:5],s1[:,:5]) and j0==j1 and R0==R1
    d=mtf((s1,j1,R1),256)
    save(dst,z,ids,13,cfg['efl'],cfg['fno'],joint=True,contact_after_element=3,predicted=d['score'][0],gap=cfg['gap'],margin=cfg['margin'])
    info=dict(source=src,grey=[i+1 for i,j in enumerate(ids) if j==grey],mtf=d,T_min=float(np.min(d['absorption_only_transmission'])))
    Path('runs/'+dst+'_release.json').write_text(json.dumps(info,indent=1)+'\n')
    print('change',dst,info['grey'],d['score'][0],info['T_min'],flush=True)

def prices(src,dst,threshold='.640'):
    assert dst.startswith(('x4','s4'))
    cfg=json.load(open('models/'+src+'.json'))
    job,x=initialize(src);job.floor=float(threshold)
    job.lock[:]=True
    x=geometry(job,x)
    r,g,M=state(job,x,8,10,256)
    ids=np.flatnonzero(g.v<1.e-6)
    free=np.delete(np.arange(33),sorted(set([6,21,31,job.zero])))
    J=g.j[ids][:,free];norm=np.linalg.norm(J,axis=1)
    grad=.25*r.v@r.j[:,free]
    nu,err=nnls((J/norm[:,None]).T,grad,maxiter=350);nu/=norm
    labels=['center_'+str(j+1)for j in range(8)]+['gap_'+str(i+1)for i in range(7)if i!=2]
    labels+=['edge_'+str(j+1)for j in range(8)]+['edgegap_'+str(i+1)for i in range(7)if i!=2]
    labels+=['cap_'+s+str(i+1)for s in '+-'for i in range(16)]+['bfd','ttl']
    labels+=['d'+s+'_'+str(f) for s in '+-'for f in (*job.fields[1:],*job.extras)]
    labels+=['T_'+str(f)+'_'+w for f in job.fields for w in 'FdC']
    assert len(labels)==len(g.v)
    values={labels[j]:v for j,v in zip(ids,nu)}
    doc=dict(src=src,floor=job.floor,slack=float(min(g.v)),T_min=float(min(job.T.v)),predicted=val(r),
             raw_norm=float(np.linalg.norm(grad)),residual=float(err),prices=values)
    Path('runs/'+dst+'_prices.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('prices',src,doc['raw_norm'],doc['residual'],doc['T_min'],sorted(values.items(),key=lambda a:-a[1])[:5],flush=True)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

