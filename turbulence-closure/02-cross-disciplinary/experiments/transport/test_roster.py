"""The two windows must compare identical models with identical budgets per H."""
import numpy as np
from contract import GROUPS,Entrant,Trial,restore_spec,order
from kf_proposals import roster
from release import conservative


def test_both_windows():
    a,b=GROUPS[:2]
    data=roster(a)
    assert data==roster(b)
    runs=[restore_spec(v) for v in data["jobs"]]
    methods={r.tag:r for r in runs}
    ref=Entrant("ngm6","kf",baseline=Trial("ngm6","ngm6",48,"cn"))
    jh=Entrant("jh","kf",baseline=Trial("jh","jh",48,"cn"))
    assert ref==methods["ngm6"] and jh==methods["jh"]
    assert len(methods)==len(runs)
    assert data["comparators"][:2]==["ngm6","jh"]
    assert "band" in methods and data["primary"] in data["detail"]
    assert data["primary"] not in data["comparators"]
    assert set(data["comparators"]+data["detail"])<=methods.keys()
    main=methods[data["primary"]]
    for c in (a,b):
        assert main.work(c.n,c.horizon)<=jh.work(c.n,c.horizon)
        for j in runs:
            raw=np.array([j.charge(c.n,t,h) for t,h in c.blocks()])
            full=np.array([conservative(j,c.n,t,h) for t,h in c.blocks()])
            assert np.all(raw>0) and np.all(raw<=full)
            assert np.isclose(raw.sum(),j.work(c.n,c.horizon),rtol=1e-13)
        for k in range(len(c.blocks())):
            assert sorted(order(c,methods,k))==sorted(methods)
