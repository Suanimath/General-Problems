"""Read-only interface for other optiland optimizers.
Each item is a measured six-element catalogue model in q4 coordinates.
No claim of official acceptance. No synthetic seven-element entries.
"""

import numpy as np
from r5ast_spc5 import read, qc


def terminals(name, valid_only=True):
    d = read(name)
    for k, t in enumerate(d["attempts"]):
        if "measure" not in t:
            continue
        if valid_only and not t["measure"]["proxy_ok"]:
            continue
        x = np.array(t["x"], float)
        ids = np.asarray(t["ids"], int)
        assert x.shape == (43,) and ids.shape == (6,)
        z, g = qc.unpack(x)
        assert np.max(abs(g - qc.G[ids])) < 2.0e-12
        slot = int(t["slot"])
        assert 6 <= slot <= 17
        config = dict(
            gap=1e-9,
            reserve=1e-9,
            cement=False,
            efl=49.500000001,
            fno=4.0799999999,
            rim_scale=1.0,
            rim_extra=1e-8,
            slot=slot,
            ids=qc.desc(ids),
            z=z.tolist(),
            proxy_um=t["measure"]["rms_um"],
            margin=t["measure"]["slack"],
        )
        yield (
            x,
            ids,
            config,
            dict(
                origin=d["key"],
                method=d["kind"],
                source=name,
                attempt=k,
                cpu_seconds=t.get("end", d["clock"]["cpu_s"]),
                proxy_score=t["measure"]["score"],
            ),
        )
