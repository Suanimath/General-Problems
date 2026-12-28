"""Ablation of the frozen image polynomial versus the prior Schur selector.
Use the same final screening and hard EFL for all arms in a merged GPU batch.
No champion identity is used to generate, score or choose designs.
"""
from r3_residual import *
from r3_profbase import propose
from r3_screenfit import schedule_cost

TAGS=['r3iseries','r3iTF','r3iHO','r3iHK','r3iseriesR']
STEPS=[(2,.8,13),(3,4.,11)]
EPS=3.e-6


def inspect_anchors(tag):
    meta=json.loads(Path('runs/'+tag+'.json').read_text())
    model=loadmap(meta['model'])
    anchor=meta['key']
    raw=np.load('runs/'+tag+'_scan.npz')
    P=raw['pair'];R=raw['R']
    assert sha256(P.tobytes()).hexdigest()==meta['sha256']
    lookup=load('r2reverse'if V[model['ref'][0]]>V[model['ref'][1]]else 'r3focus')[1]
    ref=np.flatnonzero(np.all(P==lookup,axis=1))
    assert len(ref)==1
    record=dict(key=anchor,sha256=meta['sha256'],heldout=[names[j] for j in lookup],
           matched_glass_positions=int(np.sum(lookup==model['ref'])),order='reverse'if tag.endswith('R')else 'direct')
    small=[];doc=[]
    keep=8192
    for degree in [0,1,2,3,4]:
        start=time.monotonic()
        if degree:
            m=dict(model,degree=degree)
            dim=sum(len(multi(i))for i in range(1,degree+1))+1
            a=Ranker(m,R[:dim,:dim])
            val=a.score(P)
            order=np.argsort(val,kind='stable')
            p=P[order[:keep]]
            z=a.design(p)
            if degree==4:
                assert np.array_equal(order[:keep],raw['rank'])
                assert np.allclose(val,raw['estimate'],rtol=1.e-8,atol=1.e-10)
            cost=meta['training']['fit_rays']+meta['training']['adjoint_rays']
        else:
            z,p,order,prior=propose(anchor,top=keep)
            record.update(schur=prior)
            assert np.array_equal(p,P[order[:keep]])
            z=cp.asarray(z);cost=prior['labels']
        t=time.monotonic()-start
        f=cp.full(keep,10,dtype=cp.int32);gg=cp.asarray(G[p]);pace(cp)
        proxy=cp.sqrt(merit(grids(z,gg,f,8,EPS)[:,0],.09)).get()*1.e3
        assert np.isfinite(proxy).all()
        ix=np.argsort(proxy,kind='stable')
        hit=np.flatnonzero(order==ref[0])[0]
        real=np.flatnonzero(ix==hit)
        note=dict(degree=degree,rank_analytic=int(hit+1),
            rank_real=int(real[0]+1)if len(real)else None,analytic_best=[names[j]for j in p[0]],
            real_best=[names[j]for j in p[ix[0]]],under_2=int(np.sum(proxy<2.)),under_5=int(np.sum(proxy<5.)),
            proxy=float(proxy[ix[0]]),labels_preparation=cost,seconds_to_rank=t)
        print(anchor,degree,'ranks',note['rank_analytic'],note['rank_real'],'under 2',note['under_2'],note['real_best'])
        doc.append(note)
        small.append((z[ix[:8]].get(),p[ix[:8]]))
    record.update(arms=doc,prepared_adjoint_labels=meta['training']['adjoint_rays'])
    return record,small


def run(tags,suffix=''):
    t0=time.monotonic()
    rows=[];starts=[]
    for tag in tags:
        rec,bank=inspect_anchors(tag)
        starts.extend(bank);rows.append(rec)
    Z,I=map(np.concatenate,zip(*starts))
    S=np.full(len(I),10,dtype=np.int32)
    t1=time.monotonic()
    X,c=optimize(Z,I,S,STEPS,eps=EPS,ret=True)
    raw=X[:,8].copy()
    X[:,8]=FIXED_F-100.
    pace(cp)
    q=grids(cp.asarray(X),cp.asarray(G[I]),cp.asarray(S),5,0.)[:,0]
    dense=cp.sqrt(merit(q,50.)).get()*1.e3
    k=0;ids=[]
    for record in rows:
        for arm in record['arms']:
            ix=np.arange(k,k+8)
            j=int(k+np.argmin(dense[ix]))
            arm.update(selected=j,start_rank=j-k+1,gpu_dense=float(dense[j]),pair=[names[t]for t in I[j]],
             unnormalized_EFL=float(100.+raw[j]))
            print(record['key'],arm['degree'],arm['pair'],dense[j])
            ids.append(j);k+=8
    assert k==len(X)
    meta=dict(anchors=rows,steps=STEPS,proposals=1125750,real_screen=8192,kept=8,final_grid=5,
        screen_labels=8192*9*len(grid(8)[0]),
        final_labels=schedule_cost(STEPS,8)+8*len(grid(5)[0])*9,
        fixed_efl=FIXED_F,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        final_seconds=time.monotonic()-t1,total_seconds=time.monotonic()-t0)
    path='r3benchmark'+suffix
    np.savez_compressed('models/'+path+'.npz',start=Z,z=X,i=I,s=S,c=dense,indices=ids,raw=raw)
    Path('runs/'+path+'.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':run(TAGS)
