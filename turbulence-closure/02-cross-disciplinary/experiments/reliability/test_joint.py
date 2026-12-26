import numpy as np
import pytest
from joint import at,curve


def test_strong_and_weak():
    x=np.array([.11,.22,np.inf,.1])
    y=np.array([.09,.22,np.inf,np.inf])
    r=curve(x,y)
    assert not r["weak"] and r["worst_difference"]==-1 and r["best_difference"]==1
    b=curve(x,np.array([.2,.22,np.inf,np.inf]))
    assert b["strict_some"] and b["paired_worse"]==0
    c=curve(x,x[::-1])
    assert c["weak"] and not c["strict_some"] and c["paired_worse"]>0
    assert c["left"]==c["right"]==3


def test_ties_and_limits():
    x=np.full(30,np.inf)
    assert curve(x,x)["weak"]
    assert not curve(x,x)["strict_some"]
    y=np.full(30,.2)
    assert at(y,x,.2)["only"]==30
    assert at(y,x,.199)["gain"]==0.
    assert at(y,y,.3)["p"]==1.
    with pytest.raises(ValueError):
        curve(np.array([np.nan]),np.array([1.]))
