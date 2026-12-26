import numpy as np
import pytest
from blocks import LENGTHS,REPS,multiplicities,intervals


def test_circular_multiplicities_and_missing():
    x=np.column_stack((np.full(20,2.25),np.eye(20)[:,0],np.full(20,np.nan)))
    mask=np.isfinite(x)
    mask[1:,1]=False
    for k in LENGTHS:
        a=multiplicities(20,k)
        assert np.array_equal(a.sum(axis=1),np.full(REPS,20))
        assert not a.flags.writeable
        r,s,t=intervals(x,mask,k)
        assert r["low"]==r["high"]==2.25
        assert r["empty"]==0 and s["empty"]==(a[:,0]==0).sum()
        assert s["low"]==s["high"]==1.
        assert t["empty"]==REPS and t["low"] is None and t["high"] is None


def test_circular_wraparound_and_truncation():
    a=multiplicities(17,5)
    from blocks import SEED
    rng=np.random.default_rng(SEED)
    for row in a[:100]:
        idx=[(s+j)%17 for s in rng.integers(17,size=4) for j in range(5)][:17]
        assert np.array_equal(row,np.bincount(idx,minlength=17))


def test_mismatched_masks():
    x=np.zeros((20,1))
    x[7]=np.nan
    with pytest.raises(ValueError):
        intervals(x,np.ones_like(x,dtype=bool),4)
    with pytest.raises(ValueError):
        intervals(x,np.ones(20,dtype=bool),4)
    with pytest.raises(ValueError):
        multiplicities(4,5)
