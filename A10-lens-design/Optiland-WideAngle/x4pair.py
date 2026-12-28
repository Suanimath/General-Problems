"""Signed Lagrangian second-order material pairs, actual catalogs only."""
from x4forced import *
from x4price import logthrough
from x4path import S
from x4jet import prepared
from itertools import combinations
import csv

def recommend(src,dst):
    assert dst.startswith('x4')
    data=model(src)
    I=data['I'];assert (I==grey).sum()==1
    job,_,v=prepared(src)
    os.environ['WIDE_DISCRETE']='256'
    r,g,_=job.evaluate(v,7,8)
    T0,Tj=logthrough(job,v)
    assert T0.min()>np.log(.61)
    active=np.flatnonzero(g.v<.065)
    pool=universe[(alpha[universe].max(1)<.024)&(universe!=grey)]
    order=np.flatnonzero(I!=grey)
    records={}
    conditions=[(2,3.e-7,1.6),(3,3.e-7,1.9),(4,2.e-7,.65),(1,9.e-8,1.1),(0,1.e-7,.85)]
    for kind,penalty,radius in conditions:
        u,H,X=[data[k+str(kind)]for k in 'uRT']
        scale=X/S[:,None]
        change=np.vstack((X,np.zeros((2,48)),np.eye(48)))
        T=Tj@change;A=g.j[active]@change
        # Add a diagonal trust penalty to the full signed Lagrangian model.
        Q=H+penalty*(scale.T@scale+.7*np.eye(48))
        menus=[]
        for i in range(8):
            p=positions[i]
            shift=features[pool]-features[I[i]]
            inside=np.linalg.norm(shift[:,:3],axis=1)<=radius
            ix=pool[inside];dv=shift[inside]
            bias=dv@u[p]+.5*np.sum((dv@Q[np.ix_(p,p)])*dv,axis=1)
            menus.append((p,ix,dv,bias))
        for i,j in combinations(order,2):
            p,a,m,c=menus[i];q,b,n,d=menus[j]
            score=m@Q[np.ix_(p,q)]@n.T+c[:,None]+d
            ends=np.argpartition(score.ravel(),min(85,score.size-1))[:86]
            U,V=np.unravel_index(ends,score.shape)
            delta=np.zeros((len(U),48))
            delta[:,p]=m[U];delta[:,q]=n[V]
            light=np.exp((T0+delta@T.T).min(axis=1))
            norm=np.max(abs(delta@scale.T),axis=1)
            slack=(g.v[active]+delta@A.T).min(axis=1)
            raw=delta@u+.5*np.sum((delta@H)*delta,axis=1)
            rank=score[U,V]+3.e-5*np.maximum(0.,norm-.64)**2+1.e-4*np.maximum(-slack-.001,0.)+5.e-4*np.maximum(.64-light,0.)
            for k in np.argsort(rank)[:18]:
                row=I.copy();row[i]=a[U[k]];row[j]=b[V[k]]
                if np.array_equal(row,I):continue
                key=tuple(row)
                if key in records and records[key]['merit']<=rank[k]:continue
                records[key]=dict(ids=row.tolist(),tangent_step=(X@delta[k]).tolist(),score_guess=float(raw[k]),merit=float(rank[k]),
                     predicted_min=float(light[k]),motion=float(norm[k]),slack=float(slack[k]),kind=kind,
                     replacement=[(r+1,names[row[r]])for r in range(8)if row[r]!=I[r]])
    values=sorted(records.values(),key=lambda a:a['merit'])
    Path('runs/'+dst+'_dual.json').write_text(json.dumps(dict(label=src,value=float(data['loss']),records=values),indent=1)+'\n')
    with open('runs/'+dst+'.csv','w',newline='')as f:
        w=csv.writer(f);w.writerow(['row','rank','raw_prediction','Tmin','motion','slack','H','changes'])
        for k,a in enumerate(values):w.writerow([k,a['merit'],a['score_guess'],a['predicted_min'],a['motion'],a['slack'],a['kind'],a['replacement']])
    print(src,dst,len(values),values[0]['merit'],values[0]['replacement'])
if __name__=='__main__':recommend(*sys.argv[1:])

