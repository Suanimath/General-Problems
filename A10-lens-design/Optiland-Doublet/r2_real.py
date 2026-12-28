"""Mixed low/high order screening with finite-angle rays at all three wavelengths.

Every feasible initial geometry receives a ray pass; no Seidel-score threshold.
A paraxial sensor correction is used only for ranking. Shortlisted prescriptions
use full nonlinear optimization at the same wavelengths and a single sensor.
"""
from r2_seeds import mod,spec
from gpu import grids,merit,cp
from base import G,grid,names,NC
from endpoint_seeds import memory
from project import allpairs
from duty import pace
import numpy as np
import time
import sys


def candidate_groups(rev,tags,forcing,seed,per):
    pool=allpairs()
    if rev:pool=pool[:,::-1]
    P=cp.ascontiguousarray(cp.asarray(pool,dtype=cp.int32))
    table=cp.asarray(G)
    rng=cp.random.RandomState(seed)
    nodes=grid(12)[0]
    direction=np.tile((-6.25/100.9*nodes[:,:2]*np.sqrt(nodes[:,2:])/3.).ravel(),9)
    direction=cp.asarray(direction)
    slope2=direction@direction
    retained=[];summaries=[]
    B0=98304
    start=time.monotonic()
    for serial,style in enumerate(tags):
        stock=[];accepted=0
        for off in range(0,len(pool),B0):
            pace(cp)
            B=min(len(pool)-off,B0)
            cost=cp.empty(B);s=cp.empty(B,dtype=cp.int32)
            z=cp.empty((B,9));info=cp.empty((B,10))
            rnd=rng.random_sample((B,6))
            mod.get_function("generate")(((B+127)//128,),(128,),
                (spec,P,rnd,np.int32(B),np.int32(len(P)),np.int64(off),
                 np.int32(style),np.int32(forcing),z,s,cost,info))
            viable=cp.flatnonzero(s>=0)
            if not len(viable):continue
            accepted+=len(viable)
            screen=cp.empty(len(viable))
            for m in range(0,len(viable),8192):
                pace(cp)
                sl=slice(m,m+8192)
                j=viable[sl]
                g=cp.ascontiguousarray(table[P[off+j]])
                y=grids(cp.ascontiguousarray(z[j]),g,s[j],12,.00001)[:,0]
                d=cp.clip(-cp.sum(y[:,:-NC]*direction,axis=1)/slope2,-.55,.55)
                z[j,6]=d*10.
                y[:,:-NC]+=d[:,None]*direction
                screen[sl]=cp.sqrt(merit(y,.067))*1.e3
            k=cp.argsort(screen)[:per]
            j=viable[k]
            stock.append((z[j].get(),P[j+off].get(),s[j].get(),screen[k].get(),
                     info[j].get(),cost[j].get(),np.full(len(j),style)))
        if not stock:
            print('pattern',style,'admissible',accepted)
            summaries.append((style,accepted,1.e30))
            continue
        row=list(map(np.concatenate,zip(*stock)))
        j=np.argsort(row[3])[:per*6]
        retained.append([x[j]for x in row])
        summaries.append((style,accepted,row[3][j[0]]))
        print('pattern',style,'admissible',accepted,'best',row[3][j[0]],
              'Seidel',row[5][j[0]],'elapsed',round(time.monotonic()-start,2))
        if serial%4==0:memory('scan')
    z,i,s,c,h,c3,source=map(np.concatenate,zip(*retained))
    print('totals',len(tags)*len(pool),int(sum(r[1] for r in summaries)),len(c))
    for mode in np.unique(s):
        k=np.flatnonzero(s==mode);a=k[c[k].argmin()]
        print("slot",mode,"proxy",c[a],"mono Seidel",c3[a],*[names[v]for v in i[a]])
    memory("done")
    return dict(z=z,i=i,s=s,c=c,h=h,third=c3,source=source,counts=np.array(summaries))


if __name__=='__main__':
    tag=sys.argv[1];rev,force,seed,per=map(int,sys.argv[2:6])
    tags=list(map(int,sys.argv[6:]))
    np.savez('models/'+tag+'.npz',**candidate_groups(rev,tags,force,seed,per))
