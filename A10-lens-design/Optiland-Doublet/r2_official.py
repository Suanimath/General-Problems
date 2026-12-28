"""Export *new* candidates, score with the locked evaluator, then independently ray-trace."""
import json
import hashlib
import sys
from pathlib import Path
from verify import export
from audit import audit


def check(tag):
    assert tag.startswith('r2')
    export(tag)
    report=json.loads(Path("models/"+tag+".report.json").read_text())
    assert report['official'] and report['eligible'] and not report['violations']
    if tag=='r2edge':
        bounds=json.loads(Path("runs/r2_path.json").read_text())
        rx=report["prescription"]["surfaces"][-1]
        assert rx["radius_mm"]==bounds["last_R_mm"] and rx["thickness_after_mm"]==bounds["BFD_mm"]
        a,b=bounds["candidate_score"]
        assert a<report["score"]<b
        assert report["paraxial"]["entrance_pupil_diameter_mm"]==12.5
    audit(tag)
    base=json.loads(Path("models/plane.report.json").read_text())["score"]
    actual=report["score"]
    print("candidate",tag,"score",actual,"absolute improvement",base-actual,
          "relative percentage",100.*(1.-actual/base))
    print("sha256",hashlib.sha256(Path("models/"+tag+".optiland.json").read_bytes()).hexdigest())


if __name__=="__main__":
    for name in sys.argv[1:]:check(name)
