"""One quarter of both marginal-ray and optical-position budgets.

Transfer a marginal ray on the solution manifold between nearby spectra.
Only a shared catalogue is used. Selection never consults an image score.
"""
from hashlib import sha256
from pathlib import Path
import json,sys,random,itertools
import numpy as np
from scipy.spatial import cKDTree

SIZES={1:(2655,1107,459,224,48),2:(2655,1107,459,224,48),3:(7164,1728,738,112,24)}
PARTS=[82944,980352,1186560,4229928]
SEED=23567
RUNS=[''.join(map(str,t))for t in itertools.product(range(2),range(2),range(4))]
KEYS=['index','number','param','length','value']


def slots(arm):
    if arm==0:return PARTS
    n,m,r,d,h=SIZES[arm]
    parts=[n*19*12,m*20*54,r*14*90,d*9270,h*(234*12+513*10+3120*8+9270)]
    assert sum(parts)==6479784
    return parts


def readfile(f):return json.loads(Path(f).read_bytes())
def filehash(f):return sha256(Path(f).read_bytes()).hexdigest()
def checkbytes(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def coordinates(g):
    # Refractivities determine surface bending, the ratio of Abbe numbers
    # and the second absolute Abbe number occur in the colour equation.
    n=g[:,:,1]-1.
    v=n/(g[:,:,0]-g[:,:,2])
    a=np.column_stack((n,v[:,1]/v[:,0],v[:,1]))
    assert np.all(a>0)
    return np.log(a)


def neighbours(g,i,j):
    """One donor from each of four disjoint Sobol layers, never the pair itself."""
    t=coordinates(g)
    ids=np.arange(len(g))
    selected=[]
    for layer in range(4):
        pool=np.flatnonzero(j==layer)
        assert len(pool)>=2
        own=i[pool]
        assert len(np.unique(own))==len(pool)
        d,k=cKDTree(t[own]).query(t,k=2,workers=1)
        a=pool[k[ids,(own[k[:,0]]==ids).astype(int)]]
        assert np.all(j[a]==layer)and np.all(i[a]!=ids)
        selected.append(a)
    return np.concatenate(selected)


def select(a,arm,seed):
    index=a['index']
    assert arm in range(4)
    n=1024 if arm==0 else SIZES[arm][0]
    assert n<=len(index),(arm,n,len(index))
    # Same random priority for the two arms using a common pool.
    rank=np.random.default_rng(seed+671).permutation(len(index))
    if arm==3:
        # Assign a draw depth to every member of every group. In each
        # layer the original random priority breaks ties. Give each
        # represented spectrum one path before giving any spectrum two.
        order=np.argsort(index[rank],kind='stable')
        position=np.arange(len(rank))
        change=np.r_[True,np.diff(index[rank[order]])!=0]
        depth=np.empty_like(order)
        depth[order]=position-np.maximum.accumulate(position*change)
        rank=rank[np.argsort(depth,kind='stable')]
    return np.sort(rank[:n])


def history(side,law,mode,seed):
    return dict(order=side,law=law,mode=mode,seed=seed,steps=12)


def freeze(label):
    rng=random.Random(917108)
    keys=[s+k for s in '01'for k in RUNS]
    rng.shuffle(keys)
    orders=list(map(''.join,itertools.permutations('0123')))
    rows=[]
    for j,(key,seed)in enumerate(zip(keys,rng.sample(range(230000,2100000000),len(keys)))):
        if j%4==0:
            order=rng.choice(orders)
            rotations=[order[k:]+order[:k]for k in range(4)]
            rng.shuffle(rotations)
        rows.append(dict(key=key,seed=seed,order=rotations[j%4]))
    assert len({t['seed']for t in rows})==32
    doc=dict(rows=rows,root_slots=98568,iterations=12,ray_slots=6479784,margin=1.e-9,
             threshold=.00430065,cutoff=15.,parts={str(a):slots(a)for a in range(4)},
             sources=fingerprint(),evaluator='2.1.0',contract='All optical starts reprojected in each arm. '
             'CPU proposal selection, GPU projections, GPU search, winner-only locked CPU validation. '
             'Timings include host selection and device synchronization, omit compile and file IO. '
             'A late return misses the timing test. Same orientation and initial Sobol shift in all arms.')
    f=Path('runs/'+label+'_plan.json')
    if f.exists():assert readfile(f)==doc
    else:f.write_text(json.dumps(doc,indent=2)+'\n')
    print(label,filehash(f))


def fingerprint():
    from r3_race import fingerprint as base
    paths='r3_neighbor.py r3_neighbor_gpu.py r3_neighbor_eval.py r3_quota_gpu.py r3_colour_gpu.py r3_spectraloptics.py runs/r3quotaCheck.json runs/r3cauchy.json runs/r3twelve.json'.split()
    return dict(base(),**{p:filehash(p)for p in paths})


if __name__=='__main__':freeze(sys.argv[1])

