"""DG32. Fixed-plane audits after the sign-stable Cartesian intersection revision."""
from wave_dg import *
import numpy as np
SET=[('DG06',35),('DG14',0),('DG14',34),('DG18',49),('DG20',69),('DG23',119),
     ('DG27',6),('DG27',7),('DG27',67),('DG29',15),('DG29',47),
     ('DG31',5),('DG31',21),('DG31',38),('DG31',42),('DG31',55)]
def select(root,sources):
    a={f'{tag}_{index}':read(DATA/tag/'candidates.json')[f'trial_{index}'] for tag,index in sources}
    save(root/'subset.json',a)
def audit(root,sources,nr=32,nt=104,dec=21):
    guard=Guard(root)
    angles=np.unique(np.round(np.r_[np.linspace(0.,14.,dec),9.8],10))
    select(root,sources)
    assess(root,sources,[(nr,nt)],angles,guard)
    for j,(tag,index) in enumerate(sources):
        dest=root/f'grid_{tag}_{index}.json'
        if dest.exists():continue
        v=read(DATA/tag/'candidates.json')[f'trial_{index}'];z,g=point(v)
        x=dense(z,g,v['f'],18,72,41)
        save(dest,x);guard.tick(j+1,len(sources))
if __name__=='__main__':audit(DATA/'DG32',SET)
