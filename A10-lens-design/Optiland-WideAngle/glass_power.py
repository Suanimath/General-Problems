"""Tabulate nonzero bulk absorption on all three bands from the scoring catalog.

Missing extinction values are marked and excluded from the transmission study.
This does not change the official model or the existing release reports.
"""
from optical import names, absorption, ok
from pathlib import Path
import math, json


def run():
    out = Path('runs/bulk_power.json')
    known = {}
    invalid = {}
    for k in ok:
        key = names[k]
        try:
            values = absorption(key).tolist()
            if not all(math.isfinite(a) and a > 0 for a in values):
                invalid[key] = 'missing or non-positive'
                continue
            known[key] = values
        except (ArithmeticError, ValueError, IndexError) as err:
            invalid[key] = type(err).__name__
    old = json.loads(Path('runs/attenuation.json').read_bytes())
    for k in known.keys() & old.keys():
        assert known[k] == old[k]
    print('Optiland absorption 1/mm, strictly positive', len(known), 'excluded', len(invalid))
    out.write_text(json.dumps(dict(known=known, missing=invalid), sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    run()
