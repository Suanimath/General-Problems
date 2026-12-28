"""Fixed front groups, enumerate every final glass with available three-band data."""
from flux_exchange import *


def initialize(src):
    z,i=load(src)
    x=pack(z[None],i[None])[0]
    # Use the common reference tangent as a predictor for incremental
    # dispersion changes. Always refit full geometry with actual glass.
    _,base,T,Q=profile(0.00024)
    assert base[7]==i[7]
    family=np.tile(i,(len(indices),1))
    family[:,7]=indices
    step=(coords[indices]-coords[i[7]])@T[:,21:24].T
    scales=np.minimum(1.,1.5/np.maximum(.01,np.abs(step).max(1)))
    trial=transfer(x[None,:33]+step*scales[:,None],np.full_like(G[family],1.65),G[family])
    assert np.max(abs(trial[indices==i[7]]-z[None]))<1.e-9
    return trial,family


def change(src, tag, hold=256):
    trial,family=initialize(src)
    search.stage(trial,family,tag,[(1,.017,29,3),(1,.08,28,3)],hold)
    rerank(tag)


if __name__ == '__main__':
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',cp.float64)
    for src in sys.argv[1:]: change(src,'last'+src)
