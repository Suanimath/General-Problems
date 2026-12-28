"""Hard constraint polish and public evaluator gate on real spectra."""
from r2_extended import extend
extend()
from base import *
from finish import solve
from verify import export
from project import allpairs
from pathlib import Path
from hashlib import sha256


def final(key,z,i,s,eps,depth=3):
    assert len(z)>0
    outcomes=[]
    for a in range(min(len(i),depth)):
        x=solve(z[a],i[a],s[a],eps)
        v,g,st=measure(x,i[a],s[a],5,0.)
        if g<=0.:outcomes.append((float(v),a,x))
    assert outcomes
    v,k,x=min(outcomes,key=lambda q:q[0])
    save(key,x,i[k],s[k],5,0.)
    export(key)
    d=json.load(open('models/'+key+'.report.json'))
    assert d['official'] and d['eligible'] and d['score'] is not None and not d['violations']
    return dict(key=key,pair=[names[u] for u in i[k]],slot=int(s[k]),rms_um=20.*d['score']**.5,
                score=d['score'],native_um=v,shortrank=k,feasible=len(outcomes))


def rear():
    rows=[]
    P=allpairs()
    for r in [0,1]:
        cnt=0
        short=[]
        expected=P[:,::-1] if r else P
        for k in range(8):
            tag='r3rear%d_%d'%(r,k)
            with np.load('models/'+tag+'_coarse.npz')as p:
                assert np.array_equal(p['pair'],expected[k::8])
                assert p['steps']==16 and p['parts']==8 and np.isfinite(p['proxy']).all()
                cnt+=len(p['pair'])
            with np.load('models/'+tag+'.npz')as p:
                assert len(p['z'])==160 and np.all(p['s']==11)
                short.append([p[x]for x in ('z','i','s','c')])
        assert cnt==1125750
        z,i,s,c=[np.concatenate(t) for t in zip(*short)]
        rank=np.argsort(c)
        row=final('r3exit%d'%r,z[rank],i[rank],s[rank],1.e-5,4)
        row.update(pairs=cnt,idx_sha256=sha256(expected.astype(np.int32).tobytes()).hexdigest(),
                   initial_steps=16,shortlist=len(z),coarse_top_per_block=1536)
        rows.append(row)
    Path('runs/r3rear.json').write_text(json.dumps(rows,indent=2)+'\n')


def split():
    p=np.load('models/r3stune.npz')
    rows=[]
    for r in [0,1]:
        z,i,s,c=[p[k]for k in ('z','i','s','c')]
        j=np.argsort(c)
        a=j[(V[i[j,0]]>V[i[j,1]])==r]
        rows.append(final('r3split%d'%r,z[a],i[a],s[a],.000005,1))
    Path('runs/r3split_result.json').write_text(json.dumps(rows,indent=2)+'\n')


def pairwise(tag):
    lines={}
    projected=[]
    for arm in (0,1):
        p=np.load('models/'+tag+'fit%d_coarse.npz'%arm)
        z,i,s,c=[p[k]for k in ('z','i','s','c')]
        ix=[]
        for side in [0,1]:
            q=np.load('models/'+tag+'%d_%d_seeds.npz'%(side,arm))
            assert np.all(q['i'][:,1-side]==np.tile(q['start_i'][:,1-side],4))
            assert np.all(np.isin(q['i'],unique)) or np.all(np.isin(q['i'],ok))
            ix.append(q['i'])
        assert np.array_equal(i,np.vstack(ix)) and len(c)==12000
        # Re-evaluate EVERY arm and time point at the same ray density.
        dense,con=np.array([measure(x,j,t,2,0.)[:2]for x,j,t in zip(z,i,s)]).T
        merit=np.hypot(dense,1.e3*np.maximum(0.,con)*2.)
        assert np.all(np.isfinite(merit))
        per=merit.reshape(2,4,1500).min(axis=1)
        projected.append(per)
        full=np.load('models/'+tag+'fit%d.npz'%arm)
        ix=full['c'].argsort()
        row=final(tag+'locked'+str(arm),*[full[k][ix] for k in ('z','i','s')],.000001,2)
        row.update(initial_trajectories=3000,polished_projections=len(i),real_pairs=len(np.unique(i,axis=0)),
               frames=4,proxy=np.quantile(per,[0.,.05,.25,.5,.75]).tolist(),
               per_trajectory_below_1p5=int(np.sum(per<1.5)),per_trajectory_below_1p8=int(np.sum(per<1.8)))
        lines[str(arm)]=row
    x,y=projected
    lines['summary']=dict(soft_wins_over_1nm=int(np.sum(y+.001<x)),greedy_wins_over_1nm=int(np.sum(x+.001<y)),
                         within_1nm=int(np.sum(abs(x-y)<=.001)),difference_median_um=float(np.median(x-y)))
    print(lines['summary'])
    np.savez('runs/'+tag+'_paired.npz',greedy=x,soft=y)
    Path('runs/'+tag+'_paired.json').write_text(json.dumps(lines,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='rear':rear()
    elif sys.argv[1]=='split':split()
    else:pairwise(sys.argv[1])

