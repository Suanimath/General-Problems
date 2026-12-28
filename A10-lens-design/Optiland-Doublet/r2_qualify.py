"""Check judge-resolved additional catalog records for extinction and real-ray use."""
from pathlib import Path
import json
import numpy as np
from prescription import catalog_material,WAVELENGTHS_UM


def check():
    audit=json.loads(Path("runs/r2_catalog.json").read_text())
    ok={};errors={}
    for label,triple in audit['new_spectra'].items():
        catalog,name=label.split(':',1)
        data=dict(catalog=catalog,name=name)
        try:
            glass=catalog_material(data)
            for w in WAVELENGTHS_UM:
                n,k=glass.n(w),glass.k(w)
                assert np.isfinite(n).all() and np.isfinite(k).all()
            ok[label]=triple
            print('accepted',label,*triple)
        except Exception as exc:
            errors[label]=str(exc)[:220]
            print('rejected',label,errors[label])
    doc=dict(frozen_n_and_k=ok,failed=errors)
    Path("runs/r2_qualify.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=='__main__':check()
