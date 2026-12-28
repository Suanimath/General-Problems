"""Tighten the real-arithmetic center of the score bound with extended-precision intervals."""
import numpy as np
import json
from pathlib import Path
from fractions import Fraction
import r2_path as iv


def exterior(x):
    a=float(iv.down(float(x.l)))
    b=float(iv.up(float(x.h)))
    assert Fraction(a)<=Fraction(*x.l.item().as_integer_ratio())
    assert Fraction(b)>=Fraction(*x.h.item().as_integer_ratio())
    return [a,b]


def run():
    iv.REAL=np.longdouble
    iv.sine_cosine.cache_clear()
    assert np.finfo(iv.REAL).nmant>=63
    report=json.loads(Path('models/plane.report.json').read_text())
    newer=json.loads(Path('models/r2edge.report.json').read_text())
    geom=newer['prescription']['surfaces'][-1]
    path=iv.PathCheck(report,geom["radius_mm"],geom["thickness_after_mm"])
    old=path.metric(0.)[0];new=path.metric(1.)[0]
    enclosure=json.loads(Path('runs/r2_certexact.json').read_text())
    limit=enclosure['total_gain_upper']
    assert limit>0 and enclosure['lambda_lower']>0.
    # The guarantee is over the specified local chart, with the same two
    # records, physical stop and the rule EFL<=101 treated exactly.
    lower=float(iv.down(float((new-limit).l)))
    out=dict(arithmetic='binary extended, directed expansion after each operation',
             significand_bits=int(1+np.finfo(iv.REAL).nmant),
             old=exterior(old),new=exterior(new),center_drop=exterior(old-new),
             trust_region_lower=lower,relative_improvement_upper=float(iv.up(float((iv.box(limit)/new).h))),
             official_plane=report["score"],official_r2edge=newer["score"])
    assert lower<out['new'][0]<out['new'][1]<out['old'][0]
    print(json.dumps(out,indent=2))
    Path('runs/r2_tight.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':run()
