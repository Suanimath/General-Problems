"""Run with the locked evaluator interpreter. Export only numerical input
to the separate CUDA environment, never the evaluator or patched modules."""
from challenge_evaluator import pupil_quadrature,RIM_RADIUS,RIM_SPOKES
from r2_path import grid,sine_cosine
import numpy as np,hashlib,json
from pathlib import Path


def run():
    p=pupil_quadrature(16,64)
    assert all(np.array_equal(a,b)for a,b in zip(p,grid(16,64)))
    x,y,q=p
    nodes=np.column_stack((x,y,q/q.sum()))
    assert RIM_SPOKES==256 and RIM_RADIUS==.999999
    phi=2.*np.pi*np.arange(RIM_SPOKES)/RIM_SPOKES
    rim=np.column_stack((RIM_RADIUS*np.cos(phi),RIM_RADIUS*np.sin(phi)))
    angles=np.array([[s.pair()for s in sine_cosine(a)]for a in [0.,1.5,3.]])
    np.savez_compressed('runs/r3_pupil.npz',nodes=nodes,rim=rim,angles=angles)
    doc={'locked_numpy':str(np.__version__),'sha256':{}}
    for key,data in [('nodes',nodes),('angles',angles),('rim',rim)]:
        doc['sha256'][key]=hashlib.sha256(data.tobytes()).hexdigest()
    Path('runs/r3_pupil.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(doc)


if __name__=='__main__':run()
