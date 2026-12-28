"""Physical diagnostics of the centred, two-surface transfer.
The CPU solves the minimisation over image boxes independently, with
projected-gradient iteration rather than a root bisection."""
from r3_couplet import run_cpu
from r3_charts import *
from fractions import Fraction as F


def energy(v,w):
    assert v.shape==(3,3,len(w),2,2)
    u=w[None,None,:,None].astype(np.longdouble)
    h=v.astype(np.longdouble)
    lo=h[...,0];hi=h[...,1]
    def center(x):return (x*u).sum((1,2),keepdims=True)/(3*u.sum())
    mid=center(.5*(lo+hi));y=mid
    for j in range(32):
        y=np.clip(mid,lo,hi);mid=center(y)
    # The vector y,mid is feasible. Its cost upper-bounds the relaxed
    # minimum. The projected tangent at y supplies a lower diagnostic.
    e=y-mid
    g=np.sum(e*e*u)
    low=np.sum(u*e*(2*np.where(e>=0,lo,hi)-y))
    return float(low*2500/9),float(g*2500/9),np.max(hi-lo,axis=(1,2,3)).astype(float).tolist()


def monitor(tag='r3couplet_cpu'):
    rows=[];P=catalog();nodes,rad,ang=pupil()
    t=time.monotonic()
    A=read('runs/r3phyE_rank.json')['dense_feasible']
    for rec in [A[i]for i in [0,1,2,3,4,10,11,14]]:
        g=G[P[rec['index']]]
        for scale in ('0','1/128','1/32','1/8','1/2','1'):
            B=chart('r3oct4t',scale)
            outcomes=[]
            for m in (2,3):
                v=run_cpu(B,g,nodes,ang,m)
                lo,hi,size=energy(v,nodes[:,2])
                assert lo<=hi+2.e-13
                outcomes.append(dict(low=lo,high=hi,max_width=size))
            rows.append(dict(idx=rec['index'],glass=rec['ids'],scale=scale,separate=outcomes[0],combined=outcomes[1]))
            print(rec['index'],scale,*[round(u['low'],9)for u in outcomes],*[round(max(u['max_width'])*1000,4)for u in outcomes])
    doc=dict(seconds=time.monotonic()-t,rows=rows)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':monitor()

