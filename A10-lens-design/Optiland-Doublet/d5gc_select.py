"""Apply one set of paraxial targets to the entire allowed material pool.

The ranking cost includes fixed-row inversion at every pair and new real-ray
checks. Unmatched pairs retain the original Buchdahl thick-model order.
All matching proposals compete with the common d-line starting geometry.
"""
from d5gc_match import Arm,ARMS,stat,mt
from d5gc_proposals import structural
import d5gc_principal as cubic
import d5gc_quadratic as quad
import numpy as np
from base import G
from collections import Counter

variants=['P0','P1','Q0','Q1','PQ','PQD']
for method in variants:
    assert method not in ARMS
    ARMS[method]=('buch',0,'gc')
def screens(t,P,arm,check,work):
    change=t['transfer'][1.]['change']
    stages=[]
    for family,kind in (('P',cubic),('Q',quad)):
        if family not in arm:continue
        projection=None if '0'in arm else change
        goal=kind.target(t,projection)
        stages.append((family,kind,goal))
    candidates={};priority={}
    width=3072
    for pos in range(0,len(P),width):
        chunk=P[pos:pos+width]
        n=len(chunk);f=np.full(n,t['f']);L=G[chunk]
        for family,kind,goal in stages:
            check()
            S=np.broadcast_to(goal,(n,6))
            row,j,y,z,info=kind.solve(L,S,f)
            main='cubic'if family=='P'else 'conic'
            work.update({main+'s':n,main+'_real':info['roots'],main+'_regular':info['regular'],
                         main+'_retained':info['retained'],main+'_pairs':info['distinct']})
            for k,id0 in enumerate(row):
                q=tuple(chunk[id0])
                v=np.ascontiguousarray(z[k])
                ret,d=mt.call(v,q,t['s'],2,4,0.,.65)
                work.update(proposal_screens=1)
                if ret!=1:
                    work.update(proposal_ray_fail=1)
                    continue
                code=51 if family=='P'else 52
                work.update(transfer_ray_pass=1,transfer_safe=int(d[27]>=0.))
                candidates.setdefault(q,[]).append((code,v))
                if d[28]<priority.get(q,float('inf')):priority[q]=float(d[28])
    ids=sorted(priority,key=priority.get)
    if not ids:return P,candidates
    # Preserve stable, common Buchdahl fallback ordering without building a
    # dictionary of every pair. Both catalog indices fit in 32 bits.
    lead=np.asarray(ids,dtype=P.dtype)
    def codes(x):return x[:,0].astype(np.int64)<<32|x[:,1]
    left=~np.isin(codes(P),codes(lead),kind='sort')
    assert left.sum()+len(lead)==len(P)
    return np.vstack([lead,P[left]]),candidates

class Retarget(Arm):
    def begin(self):
        super().begin()
        tic=stat()
        self.P,self.alts=screens(self.t,self.P,self.arm,self.check,self.work)
        self.phase['inverse']+=stat()-tic
        self.ranked_ns=stat()-self.start
        self.work['catalog_matches']=len(self.alts)
        self.check()
    def build(self,P):
        t=stat()
        rows,count=structural(self.t,P,'gc'if 'D'in self.arm else 'dline')
        self.work.update(count)
        for k,pair in enumerate(P):rows[k].extend(self.alts.get(tuple(pair),()))
        self.phase['inverse']+=stat()-t
        self.check()
        return rows
