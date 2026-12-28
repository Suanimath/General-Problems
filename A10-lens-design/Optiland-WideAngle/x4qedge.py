"""Locate all sampled threshold crossings q=1 and integrate the resulting area.
This avoids angular aliasing from treating a moving boundary as a 0/1 mask.
The coarse radial pass is a numerical check, not interval certification.
"""
from x4glassq import *

def area(key,m,field,w):
    s,j,R=actual(key)
    theta=(np.arange(m)+.5)*np.pi/m
    unit=np.column_stack([np.sin(theta),np.cos(theta)])
    nodes=np.arange(33)/32.
    P=(unit[:,None,:]*nodes[None,:,None]).reshape(-1,2)
    q,_=qvalue(s,j,R,field,w,P)
    cover=q.reshape(m,len(nodes))>1.
    cuts=np.nonzero(np.diff(cover.astype(int),axis=1))
    u,v=cuts
    area=cover[:,-1].astype(float)
    if len(u):
        left=nodes[v];right=nodes[v+1]
        restore=cover[u,v]
        for _ in range(33):
            mid=(left+right)*.5
            side=(qvalue(s,j,R,field,w,unit[u]*mid[:,None])[0]>1.)==restore
            left=np.where(side,mid,left);right=np.where(side,right,mid)
        np.add.at(area,u,np.where(restore,1.,-1.)*((left+right)*.5)**2)
    assert area.min()>=-1.e-10 and area.max()<=1.+1.e-10
    return dict(order=m,field=field,wave=w,area=float(area.mean()),peak_crossing_count=int(np.bincount(u).max())if len(u)else 0)

def check(key):
    assert key.startswith(('x4','s4'))
    rows=[area(key,m,30.,w)for w in range(3)for m in (384,768,1536)]
    error=max(abs(rows[i]['area']-rows[i-1]['area'])for i in (2,5,8))
    Path('runs/'+key+'_qedge.json').write_text(json.dumps(dict(rows=rows,max_change=error),indent=1)+'\n')
    print(key,[(v['wave'],v['area'])for v in rows[2::3]],error,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:check(key)

