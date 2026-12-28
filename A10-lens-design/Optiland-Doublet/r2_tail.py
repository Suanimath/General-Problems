"""Last planned reverse-order shard plus a separate block for the added spectrum."""
from r2_extended import extend
extra=extend()
from r2_atlas import scan
from project import allpairs
import time
import numpy as np
import sys


if __name__=='__main__':
    start=time.monotonic()
    full=allpairs()
    mask=np.any(np.isin(full,extra),axis=1)
    assert len(full)==1125750 and mask.sum()==1500
    if sys.argv[1:]==['both']:
        scan("r2atlas1_2",1,2,3,16,pool=full[~mask])
    if time.monotonic()-start<90.:
        scan("r2atlas1_extra",1,0,1,16,pool=full[mask])
    else:
        print('postponed extended spectrum block')
