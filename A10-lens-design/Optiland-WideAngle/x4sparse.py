"""Sparse deterministic catalogue exchanges with the new active-set QP.

Only the specified elements move. For each actual exchange proposal solve
the constrained quadratic geometric problem anew. A former active contact
can release, while new thickness, energy and envelope contacts can bind.
"""
from x4couple import *
from s4_lagrange import qp as primal
from itertools import product
import csv

def design_point(src,**kw):
    """Preserve source focal length, nominal f/# and fabrication reserves."""
    cfg=json.load(open('models/'+src+'.json'))
    note=Path('runs/'+src+'_wave.json')
    limits=json.loads(note.read_text()) if note.exists()else {}
    kw['limits']=(cfg['efl'],cfg['fno'])
    kw['guard']=float(cfg.get('gap',.0003))/.0003
    job,x=initialize(src,**kw)
    job.cap_limit=float(cfg.get('cap_limit',limits.get('cap_limit',.9965)))
    job.dlimit=float(cfg.get('dlimit',limits.get('distortion',.019998)))
    assert job.cap_limit<=.9997 and job.dlimit<.02
    return job,x

def nearest(job,x,k,n):
    ids=known[(alpha[known].max(1)<.022)&(known!=grey)]
    delta=coords[ids]-x[35+3*k:38+3*k]
    d=np.linalg.norm(delta,axis=1)
    J=np.argsort(d)
    lower=np.argsort(d+4.*alpha[ids].max(axis=1))
    keep=np.unique(np.r_[J[:n],lower[:n]])
    W=np.column_stack([coords[ids[keep]],alpha[ids[keep]]])
    _,u=np.unique(np.round(W,9),axis=0,return_index=True)
    keys=ids[keep[u]]
    return np.unique(np.r_[job.I[k],keys])

def create(src,dst,slots='8',n='140',floor='.631',regular='.000004'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    f0=float(floor);reg=float(regular)
    job,x=design_point(src);job.floor=f0
    H,c,g,J,cols,base=x4price.tangent(job,x,6,7,False)
    assert np.max(abs(g[-12:]+f0-job.T.v))<1.e-10
    col=cols[:32];sc=SCALES[col];V=J[:,:32]
    K=H[:32,:32]+np.diag(reg/sc**2)
    library=np.column_stack([coords,alpha])
    ids=np.array([int(s)-1 for s in slots])
    assert 2 not in ids and len(set(ids))==len(ids) and len(ids)<=3
    menus=[nearest(job,x,j,int(n))for j in ids]
    count=np.prod(list(map(len,menus)))
    assert 1<count<2600
    print('catalogue',src,dst,base,f0,reg,count,flush=True)
    tic=time.monotonic();bag=[]
    for values in product(*menus):
        choice=job.I.copy();choice[ids]=values
        d=(library[choice]-library[job.I]).ravel()
        om=g+J[:,32:]@d
        b=c[:32]+H[:32,32:]@d
        move,lamb=primal(K,b,om,V)
        state=om+V@move
        if min(state)<-3.e-5:continue
        y=np.r_[move,d]
        score=base+y@(c+.5*H@y)
        norm=np.max(abs(move/sc))
        cost=score+.5*reg*np.linalg.norm(move/sc)**2+3.e-7*np.dot(d,d)
        quality=cost+max(0.,norm-.45)**2*.00002
        row=[quality,score,norm,np.min(state),reg,np.min(state[-12:])+f0,np.max(lamb[-12:]),float(np.max(lamb))]
        if norm>2.:continue
        dz=np.zeros(59);dz[col]=move
        bag.append((row,choice,dz))
    if not bag:raise ValueError('No acceptable local proposal')
    bag.sort(key=lambda t:t[0])
    bag=bag[:300]
    I=np.stack([k[1]for k in bag])
    info=np.array([k[0]for k in bag])
    D=np.stack([k[2]for k in bag])
    np.savez('models/'+dst+'.npz',I=I,base=x,info=info,d=D,ref=src,slot=13)
    with open('runs/'+dst+'.csv','w',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['row','merit','estimate','scaled_max_move','predicted_min_slack','lambda','T_min','price_T','max_dual']+['glass_'+str(i+1)for i in range(8)])
        for i,K in enumerate(I):w.writerow([i,*info[i],*[names[k]for k in K]])
    print('sparse',dst,len(bag),info[0].tolist(),[names[i]for i in I[0,ids]],round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:create(*s.split(','))

