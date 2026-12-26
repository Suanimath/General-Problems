from dataclasses import replace
import numpy as np
import pytest
from roster import C,Route,configure
from generate import HERE,BASE,OPS,fuse,degree
from proposals import proposed


def trial():
    return configure(proposed(dict(layer="layer128_145_125",ijh="ijh160_163",
                                   safe="safe150",rapid="rapid135")))


def test_blocks():
    jobs=trial()
    for j in jobs.values():
        total=0.
        for t,f in C.blocks():
            steps=j.rate(t)*f
            unit=j.channels
            if j.main:
                calls=steps+9*(t==0 or t==j.pulse)
                gates=0
                if j.main.method=="line":
                    unit=unit or 5
                    gates=steps/j.main.every
                    if t==0 or t==j.pulse:
                        gates+=13-4/j.main.every
                expected=calls*unit+gates*(2.+4./96)
            else:
                base={"band":55*(100/96)**2*np.log(100)/np.log(96),
                      "fast":24*(100/96)**2*np.log(100)/np.log(96),
                      "ngm6":5*(unit or 19),"ngm4":5*unit,"jh":5*(unit or 5)}
                expected=base[j.operator]*steps
            value=j.charge(64,t,f)
            assert np.isclose(value,expected,rtol=1.e-12,atol=1.e-12)
            total+=value
        assert np.isclose(j.work(64,499),total,rtol=1.e-13)
    for k in ("ngm6","jh","lean","band"):
        assert jobs["vector"].work(64,499)<jobs[k].work(64,499)
    assert jobs["ngm6"].work(64,499)==499*48*50
    assert jobs["ngm6_mixed"].work(64,499)==499*48*65


def test_route():
    jobs=trial()
    assert jobs["vector"].main==jobs["lean"].main
    assert jobs["vector"].early==jobs["lean"].early
    assert jobs["vector"].channels==4
    assert not jobs["lean"].compressed
    assert not jobs["ngm6_mixed"].spin
    assert jobs["ngm4"].spin
    with pytest.raises(ValueError):
        replace(jobs["ngm6"],channels=9)
    with pytest.raises(ValueError):
        replace(jobs["band"],compressed=True,channels=4)


def test_source_and_mutation():
    code=OPS.read_text()+(BASE/"folded.cu").read_text()
    for spin in (True,False):
        t=fuse(code,64,spin=spin)
        assert t.count("assemble(")==2 and "spectrum[b*P+off]" not in t
        assert "for(int k=0;k<2;++k)out[(b*2+k)*P+p]" in t
        with pytest.raises(ValueError):
            fuse(t,64,spin=spin)
